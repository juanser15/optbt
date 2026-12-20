"""Vectorized path for static strategies: per-leg unit aggregates (qty 1) built once, then any weights combine them.
Same semantics as the loop (rolls, skips, expiry settlement, costs, hedge); the loop stays the reference."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from optbt.data.market import MarketData
from optbt.data.store import ChainStore
from optbt.engine.loop import _Run
from optbt.engine.result import LEDGER_COLS
from optbt.spec.strategy import Strategy


@dataclass
class UnitAgg:
    pnl: np.ndarray          # (L, n) $ P&L of +1 contract of each leg
    cost: np.ndarray         # (L, n) $ cost of trading 1 contract of each leg
    delta: np.ndarray        # (L, n) shares of delta of +1 contract (0 when flat or settled)
    value: np.ndarray        # (L, n) $ value at mid of +1 contract after the snapshot's trades (0 when flat)
    notional: np.ndarray     # (n,) 100 x spot at the open roll's entry
    trades: list             # (i, leg j, expiry, type, strike, sign, mid, spr, unit_cost, reason)
    events: list
    qa: dict
    flags: list              # per leg: [(i, detail)] where a short position would carry early-exercise risk
    stale: np.ndarray        # (L,) marks carried from an earlier quote
    stub: np.ndarray         # (L,) marks on a stub row
    first: int = 0
    extra: dict = field(default_factory=dict)


def _key(s: Strategy, market: MarketData, start, end, close_at_end) -> tuple:
    return (s.selector_key, str(start), str(end), bool(close_at_end), market.version)


class _Static(_Run):
    def build(self) -> UnitAgg:
        L, n = len(self.s.legs), len(self.cal)
        pnl, cost, delta, value = np.zeros((L, n)), np.zeros((L, n)), np.zeros((L, n)), np.zeros((L, n))
        stale, stub = np.zeros(L, np.int64), np.zeros(L, np.int64)
        flags = [[] for _ in range(L)]
        breaches = [[] for _ in range(L)]
        trades = []
        sf, pc = self.s.costs.spread_frac, self.s.costs.per_contract
        unit_qty = [1.0] * L
        R = self.rolls()
        held = None  # (book, i_last) of the open book
        from optbt.engine.loop import EUROPEAN_ROOTS
        european = self.s.underlying.upper() in EUROPEAN_ROOTS  # cash-settled index options: no early exercise
        div_idx = np.array([] if european else sorted(self.div_at), dtype=np.int64)

        def ucost(spr):
            return 100.0 * sf * (spr if np.isfinite(spr) else 0.0) + pc

        def close(book, i, reason):
            for j, p in enumerate(book.legs):
                if p.exercised:
                    continue
                k = p.series.at(i)
                spr = float(p.series.spr[k]) if k >= 0 else np.nan
                mid = float(p.series.mid[k]) if k >= 0 else np.nan
                cost[j, i] += ucost(spr)
                stale = int(p.series.stale_days[k]) if k >= 0 else -1
                trades.append((i, j, p.expiry, p.type, p.strike, -1, mid, spr, ucost(spr), reason, stale))

        for r, (i0, sexp) in enumerate(R):
            i1 = R[r + 1][0] if r + 1 < len(R) else self.i_end
            expiry = self.resolve_tenor(self.s.tenor, i0, sexp, None)
            book = self.open_book(i0, expiry, qty_override=unit_qty) if expiry else None
            if held is not None and not held.settled:
                close(held, i0, "close")
            held = None
            if book is None:
                self.event(i0, "skip_roll", self.open_fail or f"no expiry for the tenor rule at {self.cal[i0]}")
                self.qa["skipped_rolls"] += 1
                delta[:, i0] = 0.0  # flat: the hedge unwinds at its next rebalance
                value[:, i0] = 0.0
                continue
            for j, p in enumerate(book.legs):
                k = p.series.at(i0)
                spr, mid = float(p.series.spr[k]), float(p.series.mid[k])
                cost[j, i0] += ucost(spr)
                trades.append((i0, j, p.expiry, p.type, p.strike, +1, mid, spr, ucost(spr), "open", 0))
            self.event(i0, "roll", f"{expiry}")
            self.notional[i0] = book.notional
            # settlement index inside (i0, i1]
            i_set = max(book.i_expiry, i0 + 1) if book.i_expiry <= i1 else None
            last_marked = (i_set - 1) if i_set is not None else i1
            self.notional[i0 + 1:i1 + 1] = book.notional
            for j, p in enumerate(book.legs):
                cs, k0 = p.series, p.series.at(i0)
                # American call exercised/assigned at the last snapshot before an ex-date (same rule as the loop)
                ex_i = None
                if p.type == "C":
                    hi = min(i1, i_set if i_set is not None else i1 + 1) - 1
                    for x in (div_idx - 1)[(div_idx - 1 > i0) & (div_idx - 1 <= hi)]:
                        kx = cs.at(int(x))
                        if kx < 0:
                            continue
                        mid_x, intr_x, D = float(cs.mid[kx]), max(self.spot[x] - p.strike, 0.0), self.div_at[int(x) + 1]
                        if intr_x > 0 and mid_x - intr_x < D:
                            ex_i, ex_intr, ex_mid, ex_D = int(x), intr_x, mid_x, D
                            break
                lm = ex_i if ex_i is not None else last_marked
                kk = k0 + (lm - i0)
                m = cs.mid[k0:kk + 1] * 100.0
                if ex_i is not None:
                    m[-1] = 100.0 * ex_intr
                pnl[j, i0 + 1:lm + 1] += np.diff(m)
                delta[j, i0:lm + 1] = cs.delta[k0:kk + 1] * 100.0
                value[j, i0:lm + 1] = m
                if ex_i is not None:
                    value[j, ex_i] = 0.0  # exercised at intrinsic: no longer held
                end = lm - 1 if ex_i is not None else lm   # marks the loop counts for this leg
                kc = k0 + (end - i0)
                stale[j] += int((cs.stale_days[k0:kc + 1] > 0).sum())
                sd = cs.stale_days[k0:kc + 1]
                for off in np.flatnonzero(sd > 0):  # thresholded by max_stale at combine time (not in the cache key)
                    breaches[j].append((i0 + int(off), int(sd[off]), f"{p.type}{p.strike:g} {p.expiry} stale {int(sd[off])}"))
                stub[j] += int(cs.stub[k0:kc + 1].sum())
                if p.type == "C":
                    xs = (div_idx - 1)[(div_idx - 1 >= i0) & (div_idx - 1 <= min(end, i1 - 1))]
                    flags[j] += [(int(x), f"short ITM call {p.strike:g} {p.expiry} held over ex-div")
                                 for x in xs[self.spot[xs] > p.strike]]
                if p.type == "P" and not european:
                    dte = (pd.Timestamp(book.expiry) - self.cal_days[i0:last_marked + 1]).days.values
                    hit = np.flatnonzero((dte <= 7) & (p.strike > 1.05 * self.spot[i0:last_marked + 1])) + i0
                    flags[j] += [(int(i), f"short deep ITM put {p.strike:g} {p.expiry} near expiry") for i in hit]
                if ex_i is not None:
                    p.exercised = True
                    delta[j, ex_i:i1 + 1] = 0.0
                    trades.append((ex_i, j, p.expiry, p.type, p.strike, -1, ex_intr, 0.0, 0.0, "exercise",
                                   int(cs.stale_days[cs.at(ex_i)])))
                    self.event(ex_i, "early_exercise", f"C{p.strike:g} {p.expiry} ITM {ex_intr:.2f}, time value "
                                                       f"{ex_mid - ex_intr:.3f} < div {ex_D:.3f}")
                    self.qa["early_exercises"] = self.qa.get("early_exercises", 0) + 1
                elif i_set is not None:
                    S = self.spot[i_set]
                    if not np.isfinite(S):
                        ok = np.flatnonzero(np.isfinite(self.spot[:i_set + 1]))
                        S = self.spot[ok[-1]] if len(ok) else np.nan
                    intr = max(p.strike - S, 0.0) if p.type == "P" else max(S - p.strike, 0.0)
                    pnl[j, i_set] += 100.0 * intr - m[-1]
                    delta[j, i_set:i1 + 1] = 0.0
                    trades.append((i_set, j, p.expiry, p.type, p.strike, -1, intr, 0.0, 0.0, "expiry", 0))
            if i_set is not None:
                book.settled = True
                Sx = self.spot[i_set] if np.isfinite(self.spot[i_set]) else self.spot[np.flatnonzero(np.isfinite(self.spot[:i_set + 1]))[-1]]
                self.event(i_set, "expiry_settle", f"{book.expiry} S={Sx:.4f}")
                self.qa["expiry_settles"] += 1
            held = book
        if self.close_at_end and held is not None and not held.settled:
            close(held, self.i_end, "close")
            delta[:, self.i_end] = 0.0  # stock hedge unwound with the options
            value[:, self.i_end] = 0.0
        U = UnitAgg(pnl, cost, delta, value, self.notional.copy(), trades, list(self.events), dict(self.qa),
                    flags, stale, stub)
        U.extra["breaches"] = breaches
        return U

    def combine(self, U: UnitAgg) -> object:
        q = np.array([float(l.qty) * self.s.sizing.n for l in self.s.legs])
        self.opt_pnl = q @ U.pnl
        self.opt_cost = np.abs(q) @ U.cost
        self.book_delta = q @ U.delta
        self.opt_value = q @ U.value
        self.notional = U.notional.copy()
        self.events = list(U.events)
        self.qa.update({k: v for k, v in U.qa.items() if k in ("skipped_rolls", "expiry_settles", "own_delta_picks", "delta_miss",
                                                                     "early_exercises")})
        self.qa["stale_marks"], self.qa["stub_marks"] = int(U.stale.sum()), int(U.stub.sum())
        fl = [(self.cal[i], "early_exercise_risk", d) for j in range(len(q)) if q[j] < 0 for i, d in U.flags[j]]
        br = [(self.cal[i], "stale_breach", d) for j in range(len(q)) for i, n, d in U.extra["breaches"][j]
              if n > self.s.max_stale]
        self.qa["staleness_breaches"] = len(br)
        self.qa["early_exercise_flags"] = len(fl)  # exercise flags only; stale breaches are counted above
        fl = fl + br
        self.events = sorted(self.events + fl, key=lambda e: (pd.Timestamp(e[0]) if pd.notna(e[0]) else pd.Timestamp.min))
        sf = self.s.costs.spread_frac
        T = U.extra.get("trades_arr")
        if T is None:
            cols = list(zip(*U.trades)) if U.trades else [[] for _ in range(11)]
            T = U.extra["trades_arr"] = dict(i=np.array(cols[0], np.int64), j=np.array(cols[1], np.int64),
                                             expiry=np.array(cols[2], object), type=np.array(cols[3], object),
                                             strike=np.array(cols[4], float), sign=np.array(cols[5], float),
                                             mid=np.array(cols[6], float), spr=np.array(cols[7], float),
                                             uc=np.array(cols[8], float), reason=np.array(cols[9], object),
                                             stale=np.array(cols[10], np.int64),
                                             order=np.argsort(np.array(cols[0], np.int64), kind="stable"))
        o = T["order"]
        qty = T["sign"] * q[T["j"]]
        px = np.where(T["reason"] == "expiry", T["mid"],
                      T["mid"] + np.sign(qty) * sf * np.where(np.isfinite(T["spr"]), T["spr"], 0.0))
        self.ledger = pd.DataFrame({"ts": self.cal.values[T["i"][o]], "expiry": T["expiry"][o], "type": T["type"][o],
                                    "strike": T["strike"][o], "qty": qty[o], "price": px[o], "spr": T["spr"][o],
                                    "cost": np.abs(q[T["j"]])[o] * T["uc"][o], "reason": T["reason"][o],
                                    "stale": T["stale"][o]})
        self.hedge_pass()
        res = self.result()
        res.meta["engine"] = "fast"
        return res


def unit_aggregates(strategy: Strategy, store: ChainStore, market: MarketData, start=None, end=None,
                    close_at_end: bool = True) -> UnitAgg:
    """Per-leg unit aggregates for the strategy's leg selectors and schedule (quantities ignored), cached on the store."""
    cache = store.__dict__.setdefault("_unit_cache", {})
    k = _key(strategy, market, start, end, close_at_end)
    if k not in cache:
        cache[k] = _Static(strategy, store, market, start, end, close_at_end).build()
    return cache[k]


def run_static(strategy: Strategy, store: ChainStore, market: MarketData, start=None, end=None,
               close_at_end: bool = True):
    if not strategy.is_static():
        raise ValueError("run_static needs a static strategy (see Strategy.is_static)")
    U = unit_aggregates(strategy, store, market, start, end, close_at_end)
    return _Static(strategy, store, market, start, end, close_at_end).combine(U)
