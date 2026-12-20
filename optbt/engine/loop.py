"""Day loop over the clock calendar: rolls, sizing, triggers, expiry, costs. Decisions at calendar position i use
only data at positions <= i (marks, vendor greeks, spot, signals as of i)."""
from __future__ import annotations

import subprocess
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from optbt.data.market import MarketData
from optbt.data.store import ChainStore
from optbt.engine.costs import option_cost
from optbt.engine.hedge import run_hedge
from optbt.pricing.bs import bs_greeks
from optbt.engine.result import DAILY_COLS, EVENT_COLS, LEDGER_COLS, RunResult
from optbt.engine.state import Book, LegPos
from optbt.engine.triggers import evaluate_triggers, restrike
from optbt.spec.rules import ExitAt, KeepIf, TRIGGERS
from optbt.spec.strategy import (Budget, Contracts, Daily, Delta, FromSchedule, Monthly, NearestExpiry, NearestMonthly, Premium,
                                 RollDates, Strategy, TargetDTE, TenorRule, Vega, check_gamma_neutral)


def _git_version(here: Path) -> str:
    def git(*a):
        return subprocess.run(["git", "-c", "core.untrackedCache=false", *a], cwd=here, capture_output=True,
                              text=True, timeout=5).stdout.strip()
    try:
        head = git("log", "-1", "--format=%h", "--", ".") or "unknown"
        return head + ("-dirty" if git("status", "--porcelain", "--untracked-files=all", "--", ".") else "")
    except (OSError, subprocess.SubprocessError):
        return "unknown"


@lru_cache(maxsize=1)
def _package_version() -> str:
    return _git_version(Path(__file__).resolve().parents[1])


def code_version(pkg: Path | None = None) -> str:
    """Last commit that touched the package directory, suffixed -dirty when files under it differ from that commit
    or untracked (non-ignored) files exist there. Commits outside the package (registry, docs) leave it unchanged.
    The installed package's version is read once per process (the code a process runs is fixed at import)."""
    return _package_version() if pkg is None else _git_version(Path(pkg))


def held_into(ledger: pd.DataFrame, index: pd.DatetimeIndex) -> pd.Series:
    """True at a snapshot when an option position was held into it (open after every trade before that snapshot),
    i.e. when the snapshot's P&L comes from a position. Engine-agnostic: read from the ledger."""
    out = np.zeros(len(index), bool)
    if len(ledger):
        L = ledger.sort_values("ts", kind="stable")
        qty = L.qty.to_numpy(np.float64)
        pos, n_open, counts = {}, 0, np.empty(len(L), np.int64)
        for j, key in enumerate(zip(L.expiry.to_numpy(), L.type.to_numpy(), L.strike.to_numpy())):
            before = abs(pos.get(key, 0.0)) > 1e-9
            pos[key] = pos.get(key, 0.0) + qty[j]
            n_open += int(abs(pos[key]) > 1e-9) - int(before)
            counts[j] = n_open
        k = np.searchsorted(L.ts.to_numpy(dtype="datetime64[ns]"), index.to_numpy(dtype="datetime64[ns]"), "left")
        out = np.where(k > 0, counts[np.maximum(k - 1, 0)] > 0, False)
    return pd.Series(out, index=index, name="in_position")

def unsupported(s: Strategy) -> list[str]:
    """Spec fields that are accepted by the dataclasses but not wired into the engine yet."""
    out = []
    if s.hooks:
        out.append("hooks are not wired into the engine yet (Phase 2)")
    if isinstance(s.signals, dict) and s.signals:
        out.append("signal specs given as a dict need the Phase 2 signal builders; pass a DataFrame of signal rows")
    if any(isinstance(r, TRIGGERS) and not r.restrike for r in s.rules):
        out.append("triggers with restrike=False (close without re-opening) are not implemented")
    if isinstance(s.schedule, Monthly) and s.schedule.time != "15:30":
        out.append("Monthly.time other than the clock snapshot (15:30, 13:15 on half days) is not implemented")
    return out


# cash-settled European index options: no early exercise or assignment
EUROPEAN_ROOTS = frozenset({"SPX", "SPXW", "XSP", "NDX", "NDXP", "RUT", "RUTW", "VIX", "VIXW", "DJX", "OEX_EU", "MXEF", "MXEA"})

EVENT_ORDER = ("skip_roll", "roll_moved", "expiry_settle", "early_exercise", "keep", "own_delta_pick", "roll", "trigger",
               "exit",
               "restrike_skipped",
               "early_exercise_risk", "stale_breach")


class _Run:
    def __init__(self, strategy: Strategy, store: ChainStore, market: MarketData, start, end, close_at_end=True):
        bad = unsupported(strategy)
        if bad:
            raise NotImplementedError("; ".join(bad))
        self.s, self.store, self.mkt = strategy, store, market
        self.close_at_end = close_at_end
        self.book: Book | None = None
        self.last_reset = None
        sig = strategy.signals if isinstance(strategy.signals, pd.DataFrame) else None
        self.signals = sig
        self._sig_dated = False
        if sig is not None and len(sig):
            if not sig.index.is_monotonic_increasing:
                raise ValueError("signals index must be sorted")
            self._sig_dated = bool((sig.index == sig.index.normalize()).all())
        self.cal = store.calendar
        n = len(self.cal)
        self.i_start = 0 if start is None else int(np.searchsorted(self.cal.values, np.datetime64(pd.Timestamp(start))))
        if end is None:
            self.i_end = n - 1
        else:
            e = pd.Timestamp(end)
            e = e + pd.Timedelta(1, "D") - pd.Timedelta(1, "ns") if e == e.normalize() else e  # a date includes its day
            self.i_end = int(np.searchsorted(self.cal.values, np.datetime64(e), "right")) - 1
        self.spot = market.spot_series.reindex(self.cal).to_numpy(dtype=float)
        self.opt_pnl, self.opt_cost = np.zeros(n), np.zeros(n)
        self.opt_value = np.zeros(n)  # $ value of the option book at mid after the snapshot's trades
        self.stk_pnl, self.stk_cost = np.zeros(n), np.zeros(n)
        self.notional = np.full(n, np.nan)
        self.book_delta = np.zeros(n)
        if strategy.hedge.mode == "intraday" and store.clock != "all":
            raise ValueError("Hedge(mode='intraday') needs a store on clock='all'")
        if strategy.hedge.delta == "minvar":
            raise NotImplementedError("min-variance hedge delta needs the skew signal (Phase 2)")
        self.ledger, self.events = [], []
        self.qa = dict(stale_marks=0, stub_marks=0, staleness_breaches=0, own_delta_picks=0, parity_spot_days=0, skipped_rolls=0, expiry_settles=0,
                       early_exercise_flags=0, parity_resid_median=np.nan)
        self.cal_days = self.cal.normalize()
        self.day_n = self.cal_days.values.astype("datetime64[D]").astype(np.int64)  # calendar day numbers
        if self._sig_dated:
            self._sig_pos = np.searchsorted(self.signals.index.values, self.cal_days.values, "left") - 1
        div = market.dividends
        # first calendar position on or after each ex-date
        inside = (div.index >= self.cal_days[0]) & (div.index <= self.cal_days[-1])  # ex-dates before the data are ignored
        self.div_at = {}
        for k, a in zip(np.searchsorted(self.cal_days.values, div.index.values[inside]), div.values[inside]):
            self.div_at[int(k)] = self.div_at.get(int(k), 0.0) + float(a)

    # ---- schedule and tenor -----------------------------------------------------------------------------------
    def rolls(self) -> list[tuple[int, str | None]]:
        sch = self.s.schedule
        out = []
        if isinstance(sch, RollDates):
            for j, d in enumerate(sch.dates):
                day = pd.Timestamp(d)
                k = int(np.searchsorted(self.cal_days.values, np.datetime64(day)))
                if k >= len(self.cal):
                    continue  # after the data
                moved = self.cal_days[k] != day  # no session that day: roll at the next snapshot day
                # the day's clock snapshot is the last one of that day on this clock (15:30, 13:15 on half days)
                k = int(np.searchsorted(self.cal_days.values, self.cal_days.values[k], "right")) - 1
                if out and out[-1][0] >= k:
                    self.event(k, "skip_roll", f"{d}: moved onto the next roll's snapshot")
                    self.qa["skipped_rolls"] += 1
                    continue
                if moved:
                    self.event(k, "roll_moved", f"{d} -> {self.cal_days[k].date()}")
                out.append((k, sch.expiries[j] if sch.expiries else None))
        elif isinstance(sch, Monthly) and sch.day == "opex":
            days = self.cal_days.unique()
            for m in pd.period_range(days[0], days[-1], freq="M"):
                first = m.to_timestamp()
                fri = first + pd.Timedelta(days=(4 - first.weekday()) % 7 + 14)  # third Friday
                k = int(np.searchsorted(days.values, np.datetime64(fri), "right")) - 1
                if k < 0 or (fri - days[k]).days > 3:  # no session in the opex week up to Friday
                    continue
                kk = int(np.searchsorted(self.cal_days.values, days.values[k], "right")) - 1
                out.append((kk, None))
        elif isinstance(sch, Monthly):
            ym = self.cal_days.to_period("M")
            for k in np.flatnonzero(np.r_[True, ym[1:] != ym[:-1]]):
                kk = int(np.searchsorted(self.cal_days.values, self.cal_days.values[k], "right")) - 1
                out.append((kk, None))
        elif isinstance(sch, Daily):
            hh, mm = (int(x) for x in sch.time.split(":"))
            tod = (self.cal.values.astype("datetime64[m]").astype(np.int64) % 1440)
            ok = tod >= hh * 60 + mm
            idx = np.flatnonzero(ok)
            _, first = np.unique(self.day_n[idx], return_index=True)  # first snapshot at/after `time` each day
            out.extend((int(idx[f]), None) for f in first)
        return [(k, e) for k, e in out if self.i_start <= k <= self.i_end]

    def resolve_tenor(self, tenor, i: int, sched_exp: str | None, row) -> str | None:
        if isinstance(tenor, TenorRule):
            tenor = tenor.fn(row)
        ts = self.cal[i]
        if isinstance(tenor, FromSchedule):
            return sched_exp
        if isinstance(tenor, NearestMonthly):
            return self.store.nearest_monthly(ts, tenor.min_dte)
        if isinstance(tenor, NearestExpiry):
            return self.store.nearest_expiry(ts, tenor.min_dte)
        if isinstance(tenor, TargetDTE):
            return self.store.target_dte(ts, tenor.dte, self.store.expiries(ts))
        if isinstance(tenor, str):
            return tenor
        raise TypeError(f"unknown tenor {tenor!r}")

    # ---- position ---------------------------------------------------------------------------------------------
    def open_book(self, i: int, expiry: str, legs=None, qty_override: list[float] | None = None) -> Book | None:
        legs = self.s.legs if legs is None else legs
        ts = self.cal[i]
        self.open_fail = ""
        exp_day = pd.Timestamp(expiry)
        k_exp = int(np.searchsorted(self.cal_days.values, np.datetime64(exp_day), "right")) - 1
        if exp_day > self.cal_days[-1]:
            k_exp = len(self.cal)  # expires after the data ends: never settled in-sample
        if k_exp <= i:
            self.open_fail = f"{expiry}: the entry snapshot is the last one on or before expiry"
            return None
        picked = []
        check_gamma_neutral(legs)
        order = sorted(range(len(legs)), key=lambda j_: bool(legs[j_].gamma_match))  # gamma_match leg last
        for j in order:
            lg = legs[j]
            if lg.gamma_match:
                g_other = sum(float(lg_.qty) * float(cs_.gamma[cs_.at(i)]) for _, lg_, _, cs_ in picked)
                k = self.store.pick_gamma(ts, expiry, lg.type, -g_other / float(lg.qty), self.spot[i])
            elif lg.delta is not None:
                k, d_hit = self.store.pick(ts, expiry, lg.type, lg.delta, with_delta=True)
                if k is not None:
                    self.qa.setdefault("delta_miss", []).append(abs(d_hit - lg.delta))
                if k is None:  # vendor greeks may be missing that day: own IV/delta from the mid quotes
                    day = self.cal_days[i]
                    k = self.store.pick_own_delta(ts, expiry, lg.type, lg.delta, self.spot[i], self.mkt.rate(day),
                                                  self.mkt.qyield(day))
                    if k is not None:
                        self.qa["own_delta_picks"] = self.qa.get("own_delta_picks", 0) + 1
                        self.event(i, "own_delta_pick", f"{lg.type} {lg.delta:+.2f} {expiry} -> {k:g}")
            elif lg.moneyness is not None:
                k = self.store.pick_moneyness(ts, expiry, lg.type, lg.moneyness, self.spot[i])
            else:
                k = lg.strike
            if k is None:
                self.open_fail = f"no two-sided quote for a target leg on {expiry}"
                return None
            cs = self.store.series(expiry, lg.type, k)
            if cs is None or cs.at(i) < 0 or not np.isfinite(cs.mid[cs.at(i)]):
                self.open_fail = f"no quote for {lg.type}{k:g} {expiry}"
                return None
            if cs.stale_days[cs.at(i)] > 0:  # never trade on a carried (stale or stub) quote
                self.open_fail = f"stale quote for {lg.type}{k:g} {expiry} ({int(cs.stale_days[cs.at(i)])} steps)"
                return None
            picked.append((j, lg, k, cs))
        picked.sort(key=lambda t_: t_[0])  # back to spec order
        mids = [float(cs.mid[cs.at(i)]) for _, _, _, cs in picked]
        # zero-premium ratio: premium of the numeric legs (kept quantities on a re-strike) / premium of the ratio legs
        qn = [abs(qty_override[n_]) if (qty_override is not None and qty_override[n_] is not None)
              else (0.0 if isinstance(lg.qty, str) else abs(float(lg.qty))) for n_, (_, lg, _, _) in enumerate(picked)]
        num = sum(q_ * m for q_, (_, lg, _, _), m in zip(qn, picked, mids) if not isinstance(lg.qty, str))
        den = sum(m for (_, lg, _, _), m in zip(picked, mids) if lg.qty == "zero_premium")
        # ratio legs take the side opposite to the numeric legs' net premium (short wings against a long body)
        signed = sum((qty_override[n_] if qty_override is not None and qty_override[n_] is not None else float(lg.qty)) * m
                     for n_, ((_, lg, _, _), m) in enumerate(zip(picked, mids)) if not isinstance(lg.qty, str))
        zp_sign = 1.0 if signed <= 0 else -1.0
        gn_q = None
        if any(lg.qty == "gamma_neutral" for _, lg, _, _ in picked):
            check_gamma_neutral([lg for _, lg, _, _ in picked])
            gam = [float(cs.gamma[cs.at(i)]) for _, _, _, cs in picked]
            g_fixed = sum((qty_override[n_] if qty_override is not None and qty_override[n_] is not None else float(lg.qty)) * g_
                          for n_, ((_, lg, _, _), g_) in enumerate(zip(picked, gam)) if lg.qty != "gamma_neutral")
            g_leg = sum(g_ for (_, lg, _, _), g_ in zip(picked, gam) if lg.qty == "gamma_neutral")
            if not (np.isfinite(g_fixed) and np.isfinite(g_leg)) or abs(g_leg) < 1e-12:
                self.open_fail = f"gamma_neutral: vendor gamma missing or ~0 on {expiry}"
                return None
            gn_q = -g_fixed / g_leg
        out = []
        for n_, ((j, lg, k, cs), m) in enumerate(zip(picked, mids)):
            q = gn_q if lg.qty == "gamma_neutral" else ((zp_sign * num / den) if lg.qty == "zero_premium" else float(lg.qty))
            if qty_override is not None and qty_override[n_] is not None:
                q = qty_override[n_]
            out.append(LegPos(lg.type, float(k), expiry, q, lg.delta, cs, j))
        b = Book(out, expiry, i, k_exp, notional=100.0 * self.spot[i])
        b.meta["spec_legs"] = tuple(legs)
        b.exp_n = int(np.datetime64(expiry, "D").astype(np.int64))
        return b

    def trade(self, book: Book, i: int, sign: int, reason: str) -> float:
        """sign +1 opens the book, -1 closes it; returns $ cost"""
        c = 0.0
        sf = self.s.costs.spread_frac
        for p in book.legs:
            if p.exercised:
                continue
            k = p.series.at(i)
            spr = float(p.series.spr[k]) if k >= 0 else np.nan
            mid = float(p.series.mid[k]) if k >= 0 else np.nan
            q = sign * p.qty
            cost = option_cost(q, spr, self.s.costs)
            px = mid + np.sign(q) * sf * (spr if np.isfinite(spr) else 0.0)
            stale = int(p.series.stale_days[k]) if k >= 0 else -1
            self.ledger.append((self.cal[i], p.expiry, p.type, p.strike, q, px, spr, cost, reason, stale))
            c += cost
        return c

    def settle(self, book: Book, i: int) -> float:
        """intrinsic value at the last snapshot on or before expiry, no cost; returns book value.
        Spot: the snapshot's, else the last finite spot at or before it."""
        S = self.spot[i]
        if self.s.settle == "close":
            day = self.cal_days[i]
            c = self.mkt.close_series
            if day in c.index and np.isfinite(c.loc[day]):
                S = float(c.loc[day])
            else:
                self.event(i, "expiry_settle", f"{book.expiry}: no close for {day.date()}, snapshot spot used")
        if not np.isfinite(S):
            ok = np.flatnonzero(np.isfinite(self.spot[:i + 1]))
            S = self.spot[ok[-1]] if len(ok) else np.nan
        v = 0.0
        for p in book.legs:
            if p.exercised:
                continue
            intr = max(p.strike - S, 0.0) if p.type == "P" else max(S - p.strike, 0.0)
            v += p.qty * 100.0 * intr
            self.ledger.append((self.cal[i], p.expiry, p.type, p.strike, -p.qty, intr, 0.0, 0.0, "expiry", 0))
        self.event(i, "expiry_settle", f"{book.expiry} S={S:.4f}")
        self.qa["expiry_settles"] += 1
        book.settled = True
        return v

    def event(self, i, kind: str, detail: str = ""):
        self.events.append((self.cal[i] if i is not None else pd.NaT, kind, detail))

    def exercise_calls(self, book: Book, i: int, v: float) -> tuple[float, float]:
        """At the last snapshot before an ex-dividend date, an ITM call whose time value is below the dividend is
        exercised (long) or assigned (short) at intrinsic. Returns (book value with those legs at intrinsic, book value
        without them)."""
        D, S = self.div_at[i + 1], self.spot[i]
        out = v
        for p in book.legs:
            if p.exercised or p.type != "C":
                continue
            k = p.series.at(i)
            if k < 0:
                continue
            mid, intr = float(p.series.mid[k]), max(S - p.strike, 0.0)
            if intr > 0 and mid - intr < D:
                v += p.qty * 100.0 * (intr - mid)
                out += p.qty * 100.0 * (intr - mid) - p.qty * 100.0 * intr
                p.exercised = True
                self.ledger.append((self.cal[i], p.expiry, p.type, p.strike, -p.qty, intr, 0.0, 0.0, "exercise",
                                    int(p.series.stale_days[k])))
                self.event(i, "early_exercise", f"C{p.strike:g} {p.expiry} ITM {intr:.2f}, time value {mid - intr:.3f} < div {D:.3f}")
                self.qa["early_exercises"] = self.qa.get("early_exercises", 0) + 1
        return v, out

    def flags(self, book: Book, i: int, closing: bool = False) -> None:
        if book.settled or self.s.underlying.upper() in EUROPEAN_ROOTS:
            return
        for p in book.legs:
            if p.exercised:
                continue
            k = p.series.at(i)
            if k >= 0:
                self.qa["stale_marks"] += int(p.series.stale_days[k] > 0)
                self.qa["stub_marks"] += int(bool(p.series.stub[k]))
                if p.series.stale_days[k] > self.s.max_stale:
                    self.qa["staleness_breaches"] += 1
                    self.event(i, "stale_breach", f"{p.type}{p.strike:g} {p.expiry} stale {int(p.series.stale_days[k])}")
        S = self.spot[i]
        if (i + 1) in self.div_at and not closing:  # decision time: the last snapshot before the ex-date
            for p in book.legs:
                if p.type == "C" and p.qty < 0 and not p.exercised and S > p.strike:
                    self.event(i, "early_exercise_risk", f"short ITM call {p.strike:g} {p.expiry} held over ex-div")
                    self.qa["early_exercise_flags"] += 1
        dte = book.exp_n - self.day_n[i]
        if dte <= 7:
            for p in book.legs:
                if p.type == "P" and p.qty < 0 and p.strike > 1.05 * S:
                    self.event(i, "early_exercise_risk", f"short deep ITM put {p.strike:g} {p.expiry} near expiry")
                    self.qa["early_exercise_flags"] += 1

    def delta_shares(self, book: Book | None, i: int) -> float:
        if book is None or book.settled:
            return 0.0
        d = 0.0
        if self.s.hedge.delta == "chain":
            for p in book.legs:
                if not p.exercised:
                    d += p.qty * 100.0 * p.field("delta", i)
        else:  # "bs": own Black-Scholes delta from the vendor IV
            day = self.cal_days[i]
            T = max((pd.Timestamp(book.expiry) + pd.Timedelta(16, "h") - self.cal[i]).total_seconds(), 0.0) / (365 * 86400)
            r, q = self.mkt.rate(day), self.mkt.qyield(day)
            for p in book.legs:
                if p.exercised:
                    continue
                g = bs_greeks(self.spot[i], p.strike, T, p.field("iv", i), r, q, p.type)
                d += p.qty * 100.0 * float(g["delta"])
        return d if np.isfinite(d) else 0.0

    # ---- sizing and signals ---------------------------------------------------------------------------------
    def row(self, i: int):
        """Signal row usable at calendar position i (no look-ahead):
        - rows stamped with a time are used at the snapshot with exactly that timestamp;
        - date-only rows (midnight) are assumed available after that day's close, so snapshot i sees the latest
          date-only row dated strictly before its own day."""
        if self.signals is None:
            return None
        if self._sig_dated:
            k = self._sig_pos[i]
            return self.signals.iloc[k] if k >= 0 else None
        ts = self.cal[i]
        return self.signals.loc[ts] if ts in self.signals.index else None

    def size(self, book: Book, i: int, row) -> None:
        sz = self.s.sizing
        if isinstance(sz, Contracts):
            for p in book.legs:
                p.qty = p.qty * sz.n
            return
        if isinstance(sz, Delta):
            base = sum(p.qty * p.field("delta", i) for p in book.legs)  # shares per share of notional
            target = sz.frac
            if not np.isfinite(base) or abs(base) < 1e-9:
                raise ValueError(f"Delta sizing at {self.cal[i]}: book delta {base!r} is ~0 or missing; size this "
                                 f"structure with Contracts")
            for p in book.legs:
                p.qty *= target / abs(base)
            return
        if isinstance(sz, Vega):
            base = sum(p.qty * p.field("vega", i) * 100.0 for p in book.legs)
            target = sz.frac * book.notional
        else:
            base = 0.0
            for p in book.legs:
                base += p.qty * p.mark(i) * 100.0
            target = sz.frac * book.notional if isinstance(sz, Premium) else sz.fn(self.cal[i], row, book.notional)
        # scale by |base|: a credit book is sized on the premium it receives, a debit book on what it pays
        if not np.isfinite(target) or not np.isfinite(base) or abs(base) < 1e-9 * max(book.notional, 1.0):
            what = "vega" if isinstance(sz, Vega) else "premium"
            raise ValueError(f"{type(sz).__name__} sizing at {self.cal[i]}: book {what} {base!r} is ~0 or target "
                             f"{target!r} is not finite; size this structure with Contracts")
        f = target / abs(base)
        for p in book.legs:
            p.qty *= f

    # ---- main loop --------------------------------------------------------------------------------------------
    def go(self) -> RunResult:
        R = self.rolls()
        keepif = next((r for r in self.s.rules if isinstance(r, KeepIf)), None)
        trig_rules = [r for r in self.s.rules if isinstance(r, TRIGGERS)]
        exit_at = next((r for r in self.s.rules if isinstance(r, ExitAt)), None)
        v_prev = 0.0
        for r, (i0, sexp) in enumerate(R):
            i1 = R[r + 1][0] if r + 1 < len(R) else self.i_end
            row = self.row(i0)
            book = self.book
            keep = (keepif is not None and book is not None and not book.settled and keepif.fn(row)
                    and book.exp_n - self.day_n[i0] >= keepif.min_dte)
            if keep:
                book.notional = 100.0 * self.spot[i0]
                self.event(i0, "keep", book.expiry)
            else:
                expiry = self.resolve_tenor(self.s.tenor, i0, sexp, row)
                legs = tuple(self.s.leg_rule(row)) if self.s.leg_rule is not None else self.s.legs
                new = self.open_book(i0, expiry, legs=legs) if expiry else None
                if book is not None and not book.settled:
                    self.opt_cost[i0] += self.trade(book, i0, -1, "close")
                self.book = book = None
                if new is None:
                    self.event(i0, "skip_roll", getattr(self, "open_fail", "") or f"no expiry for the tenor rule at {self.cal[i0]}")
                    self.qa["skipped_rolls"] += 1
                    self.book_delta[i0] = 0.0  # flat: the hedge unwinds at its next rebalance
                    self.opt_value[i0] = 0.0
                    continue
                self.size(new, i0, row)
                self.book = book = new
                self.opt_cost[i0] += self.trade(book, i0, +1, "open")
                book.entry_val = book.value(i0)
                self.event(i0, "roll", f"{expiry}")
            self.notional[i0] = book.notional
            v_prev = book.value(i0)
            self.opt_value[i0] = v_prev
            self.flags(book, i0)
            self.book_delta[i0] = self.delta_shares(book, i0)
            for i in range(i0 + 1, i1 + 1):
                book = self.book
                self.notional[i] = book.notional
                if not book.settled and i >= book.i_expiry:
                    v = self.settle(book, i)
                    self.opt_pnl[i] += v - v_prev
                    v_prev = 0.0
                    self.opt_value[i] = 0.0
                    continue
                if book.settled:
                    continue
                v = book.value(i)
                v_after = v
                if i < i1 and (i + 1) in self.div_at and self.s.underlying.upper() not in EUROPEAN_ROOTS:
                    v, v_after = self.exercise_calls(book, i, v)
                self.opt_pnl[i] += v - v_prev
                v = v_after
                if exit_at is not None and i < i1 and not book.settled and abs(book.entry_val) > 0:
                    pnl, base = v - book.entry_val, abs(book.entry_val)
                    hit = ("take_profit" if exit_at.take_profit is not None and pnl >= exit_at.take_profit * base else
                           "stop_loss" if exit_at.stop_loss is not None and pnl <= -exit_at.stop_loss * base else None)
                    if hit:
                        self.opt_cost[i] += self.trade(book, i, -1, "exit_close")
                        book.settled = True  # flat until the next scheduled entry
                        self.event(i, "exit", f"{hit}: P&L {pnl:+.2f} on |entry| {base:.2f}")
                        self.book_delta[i] = 0.0
                        self.opt_value[i] = 0.0
                        v_prev = 0.0
                        continue
                if i < i1 and trig_rules and not book.settled:
                    fired = evaluate_triggers(self, i, self.s.rules, self.row(i), book=book, value=v)
                    if fired is not None:
                        new = restrike(self, i, book=book)
                        if new is not None:
                            self.opt_cost[i] += (self.trade(book, i, -1, "restrike_close")
                                                 + self.trade(new, i, +1, "restrike_open"))
                            self.book = book = new
                            v = book.value(i)
                            book.entry_val = v
                            self.last_reset = int(self.day_n[i])
                            self.event(i, "trigger", fired)
                self.flags(book, i, closing=(i == i1))
                self.book_delta[i] = self.delta_shares(book, i)
                self.opt_value[i] = v
                v_prev = v
        if self.close_at_end and self.book is not None and not self.book.settled:
            self.opt_cost[self.i_end] += self.trade(self.book, self.i_end, -1, "close")
            self.book_delta[self.i_end] = 0.0  # stock hedge unwound with the options
            self.opt_value[self.i_end] = 0.0
        self.hedge_pass()
        return self.result()

    def hedge_pass(self) -> None:
        self.qa["spot_missing_ts"] = int((~np.isfinite(self.spot[self.i_start:self.i_end + 1])).sum())
        self.qa["rebalances"] = 0
        self.hedge_shares = np.zeros(len(self.cal))
        mode = self.s.hedge.mode
        if mode == "none":
            return
        first = self.rolls_first()
        ok = np.isfinite(self.spot)
        if mode == "intraday":
            reb = ok.copy()
        else:  # daily: last snapshot with a spot on each day
            reb = np.zeros(len(self.cal), bool)
            idx = np.flatnonzero(ok)
            days = self.cal_days.values[idx]
            reb[idx[np.r_[days[1:] != days[:-1], True]]] = True
        divs = np.zeros(len(self.cal))
        for k, a in self.div_at.items():
            divs[k] += a
        rates = np.array([self.mkt.rate(d) for d in self.cal_days[first:self.i_end + 1]])
        rr = np.zeros(len(self.cal))
        rr[first:self.i_end + 1] = rates
        h, pnl, cost, nreb = run_hedge(self.book_delta, self.spot, self.mkt.spot_spread_series.reindex(self.cal).to_numpy(float),
                                       self.cal.values, rr, divs, reb, self.s.costs, first, self.i_end)
        self.stk_pnl[:] += pnl
        self.stk_cost[:] += cost
        self.hedge_shares = h
        self.qa["rebalances"] = nreb

    def result(self) -> RunResult:
        R = self.rolls_first()
        sl = slice(R, self.i_end + 1)
        daily = pd.DataFrame({"opt_pnl": self.opt_pnl[sl], "opt_cost": self.opt_cost[sl], "stk_pnl": self.stk_pnl[sl],
                              "stk_cost": self.stk_cost[sl], "notional": self.notional[sl],
                              "opt_value": self.opt_value[sl]}, index=self.cal[sl])
        daily["notional"] = daily.notional.ffill()
        daily["pnl"] = daily.opt_pnl - daily.opt_cost + daily.stk_pnl - daily.stk_cost
        daily["ret"] = daily.pnl / daily.notional
        from optbt.engine.checks import parity_residuals
        rolls_ts = [t for t, k, _ in self.events if k == "roll"]
        if rolls_ts:
            pick = sorted({rolls_ts[int(round(x))] for x in np.linspace(0, len(rolls_ts) - 1, min(20, len(rolls_ts)))})
            pr = parity_residuals(self.store, self.mkt, pick)
            self.qa["parity_resid_median"] = float(pr.median()) if len(pr) else np.nan
            self.qa["parity_resid_n"] = int(len(pr))
        src = self.mkt.spot_source_series.reindex(daily.index)
        self.qa["parity_spot_days"] = int(src.isin(["parity", "parity_legacy"]).sum())
        miss = np.asarray(self.qa.pop("delta_miss", []), float)  # |delta hit - target| per delta-picked leg
        self.qa["delta_pick_n"] = int(len(miss))
        self.qa["delta_miss_median"] = float(np.median(miss)) if len(miss) else np.nan
        self.qa["delta_miss_max"] = float(miss.max()) if len(miss) else np.nan
        meta = dict(execution_mode=getattr(self.store, "execution_mode", "C_quotes"),data_version=self.store.data_version, market_version=self.mkt.version,
                    config_hash=self.s.config_hash(), code_version=code_version(), close_at_end=self.close_at_end,
                    clock=self.store.clock, start=str(self.cal[sl][0]) if len(daily) else None,
                    end=str(self.cal[self.i_end]))
        ledger = self.ledger if isinstance(self.ledger, pd.DataFrame) else pd.DataFrame(self.ledger, columns=list(LEDGER_COLS))
        extra = {"book_delta_shares": pd.Series(self.book_delta[sl], index=daily.index),
                 "hedge_shares": pd.Series(getattr(self, "hedge_shares", np.zeros(len(self.cal)))[sl], index=daily.index),
                 "in_position": held_into(ledger, daily.index)}
        self.qa.update({f"market_{k}": v for k, v in self.mkt.qa.items()})
        ev = pd.DataFrame(self.events, columns=list(EVENT_COLS))
        ev["_r"] = ev.kind.map({k: n for n, k in enumerate(EVENT_ORDER)}).fillna(len(EVENT_ORDER))
        ev = ev.sort_values(["ts", "_r", "detail"], kind="stable", na_position="first").drop(columns="_r")
        return RunResult(extra=extra, daily=daily[list(DAILY_COLS)], ledger=ledger,
                         events=ev.reset_index(drop=True), qa=self.qa, meta=meta)

    def rolls_first(self) -> int:
        """first snapshot with an open position (the run's P&L starts there)"""
        if isinstance(self.ledger, pd.DataFrame):
            led = list(self.ledger.ts[self.ledger.reason == "open"])
        else:
            led = [x[0] for x in self.ledger if x[8] == "open"]
        first = min(led) if led else self.cal[self.i_start]
        return int(np.searchsorted(self.cal.values, np.datetime64(first)))


def run(strategy: Strategy, store: ChainStore, market: MarketData, start: str | None = None,
        end: str | None = None, close_at_end: bool = True, engine: str = "auto") -> RunResult:
    """Run a strategy on the store's clock. See RunResult for units.
    close_at_end=False leaves the last book marked at mid without an exit trade (the signals study's convention).
    engine: "auto" (fast path for static strategies), "loop" or "fast"."""
    if engine == "fast" or (engine == "auto" and strategy.is_static()):
        from optbt.engine.fastpath import run_static
        res = run_static(strategy, store, market, start, end, close_at_end)
    else:
        res = _Run(strategy, store, market, start, end, close_at_end).go()
        res.meta["engine"] = "loop"
    res.meta["window"] = [None if start is None else str(start), None if end is None else str(end)]  # as requested
    return res
