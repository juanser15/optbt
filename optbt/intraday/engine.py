"""Minute engine: decide on the quotes standing at minute m, fill at minute m + latency at the bid (sells) or ask (buys).

- Every session starts and ends flat. Positions still open at `flat_by` are closed at the bid/ask; whatever cannot be
  closed (no quote) settles at expiry intrinsic against the official close if it expires that day, and is otherwise
  marked at its last mid and reported in `notes`.
- An order fills only against a quote no older than `max_age` minutes with a price and size on the needed side; an unfilled
  remainder is retried each minute while the target stands. `size_frac` caps a fill at that share of displayed size.
- Delta hedge: the parity forward of the nearest expiry stands in for the stock/future, traded `latency` minutes after the
  decision with `hedge_bp` of notional as cost. Deltas are Black-76 on the mid with trading-minute time to the close.
- Account: NAV carries over between sessions, marks at mid, returns are excess of cash. Qty in contracts, multiplier 100."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from optbt.intraday.data import MinuteStore, Session
from optbt.pricing.bs import bs_greeks, implied_vol

MULT = 100.0
YEAR_MIN = 252 * 390.0


@dataclass(frozen=True)
class Exec:
    latency: int = 1
    max_age: int = 5
    size_frac: float = 1.0
    commission: float = 0.65
    hedge_bp: float = 0.25
    slippage: float = 0.0     # extra $ per share paid on every option fill, on top of crossing the spread

    def __post_init__(self):
        if self.latency < 1:
            raise ValueError("latency must be at least 1 minute: a fill on the decision's own quote looks ahead")


class MinuteContext:
    """What the strategy may see at minute m: quotes, forwards and its own book up to m."""

    def __init__(self, s: Session, m: int, nav: float, pos: dict, state: dict, past: dict):
        self._s, self.m, self.nav, self.positions, self.state, self.past = s, m, nav, dict(pos), state, past
        self.root, self.day, self.minutes_left = s.root, s.day, s.end - m
        self.contracts = s.contracts

    def bid(self, i=slice(None)): return self._s.bid[i, self.m]
    def ask(self, i=slice(None)): return self._s.ask[i, self.m]
    def age(self, i=slice(None)): return self._s.age[i, self.m]

    def mid(self, i=slice(None)):
        b, a = self.bid(i), self.ask(i)
        return np.where((b > 0) & (a >= b), (b + a) / 2, np.nan)

    def forward(self, dte: int = 0) -> float:
        """parity forward, NaN when it could not be computed in the last 5 minutes"""
        f = self._s.F.get(dte)
        return float(f[self.m]) if f is not None and self._s.F_age[dte][self.m] <= 5 else np.nan

    def forward_path(self, dte: int = 0) -> np.ndarray:
        """forwards at minutes 0..m (a copy: the future is not reachable)"""
        return self._s.F[dte][: self.m + 1].copy()

    def T(self, dte: int = 0) -> float:
        return years(self._s, self.m, dte)

    def chain(self, dte: int = 0) -> pd.DataFrame:
        """quoted contracts of one expiry with mid, iv, delta, gamma, vega ($ per 1.00 vol per share)"""
        c = self.contracts
        c = c[c.dte == dte]
        ix = c.index.to_numpy()
        c = c.assign(bid=self.bid(ix), ask=self.ask(ix), mid=self.mid(ix), age=self.age(ix))
        F, T = self.forward(dte), self.T(dte)
        c = c[c.mid.notna()]
        if not np.isfinite(F) or T <= 0 or c.empty:
            return c.iloc[0:0].assign(iv=[], delta=[], gamma=[], vega=[])
        k, ty = c.strike.to_numpy(float), c["type"].to_numpy()
        iv = implied_vol(c.mid.to_numpy(float), F, k, T, 0.0, 0.0, ty)
        g = bs_greeks(F, k, T, np.where(np.isfinite(iv), iv, 0.2), 0.0, 0.0, ty)
        return c.assign(iv=iv, **{n: np.where(np.isfinite(iv), g[n], np.nan) for n in ("delta", "gamma", "vega")})


def years(s: Session, m: int, dte: int) -> float:
    d = int(np.busday_count(s.day.date(), (s.day + pd.Timedelta(dte, "D")).date())) if dte else 0
    return max(s.end - m, 0) / YEAR_MIN + d / 252.0


def book_delta(s: Session, m: int, pos: dict) -> float:
    """share delta of the option book at m; deep options with no usable vol count as intrinsic (0 or 1)"""
    if not pos:
        return 0.0
    ix = np.fromiter(pos, int)
    c = s.contracts.loc[ix]
    F = np.array([s.F[d][m] if d in s.F else np.nan for d in c.dte])
    T = np.array([years(s, m, d) for d in c.dte])
    b, a = s.bid[ix, m], s.ask[ix, m]
    mid = np.where(a > 0, (b + a) / 2, np.nan)
    k, ty = c.strike.to_numpy(float), c["type"].to_numpy()
    T_ = np.maximum(T, 0.5 / YEAR_MIN)
    iv = implied_vol(mid, F, k, T_, 0.0, 0.0, ty)
    dl = bs_greeks(F, k, T_, np.where(np.isfinite(iv), iv, 0.2), 0.0, 0.0, ty)["delta"]
    step = np.where(ty == "C", (F > k) * 1.0, (F < k) * -1.0)
    dl = np.where(np.isfinite(iv), dl, step)
    return float(np.nansum(dl * np.fromiter(pos.values(), float)) * MULT)


def run_session(s: Session, strat, nav: float, ex: Exec, past: dict, notes: list) -> dict:
    strat.new_session(s.root, s.day)
    state: dict = {}
    pos: dict[int, float] = {}
    mark: dict[int, float] = {}
    trades, path = [], np.full(s.end + 1, np.nan)
    path[0] = nav
    hs, hF = 0.0, np.nan
    d0 = min(s.F) if s.F else None
    und = s.F[d0] if d0 is not None else np.full(s.end + 1, np.nan)
    orders: dict[int, dict] = {}     # fill minute -> target decided earlier
    hedges: dict[int, float] = {}    # fill minute -> share target
    target: dict[int, float] | None = None
    flat = min(int(getattr(strat, "flat_by", s.end - 5)), s.end)
    he = int(getattr(strat, "hedge_every", 0) or 0)
    cost_o = cost_h = pnl_o = pnl_h = 0.0
    n = 0
    for m in range(1, s.end + 1):
        # 1. mark to the mid standing now
        for i, q in pos.items():
            b, a = s.bid[i, m], s.ask[i, m]
            if a > 0 and a >= b:
                x = (b + a) / 2
                pnl_o += q * MULT * (x - mark[i]); nav += q * MULT * (x - mark[i]); mark[i] = x
        if hs and np.isfinite(und[m]):
            d = hs * (und[m] - hF); pnl_h += d; nav += d; hF = und[m]
        # 2. fills decided earlier
        if m in orders:
            target = orders.pop(m)
        if m == flat:
            target = {}
        if target is not None:
            for i in sorted(set(target) | set(pos)):
                dq = target.get(i, 0.0) - pos.get(i, 0.0)
                if abs(dq) < 1e-9 or s.age[i, m] > ex.max_age:
                    continue
                px, sz = (s.ask[i, m], s.asz[i, m]) if dq > 0 else (s.bid[i, m], s.bsz[i, m])
                b, a = s.bid[i, m], s.ask[i, m]
                if px <= 0 or sz <= 0 or a < b:
                    continue
                cap = np.floor(sz * ex.size_frac)
                f = np.sign(dq) * min(abs(dq), cap)
                if f == 0:
                    continue
                mid = (b + a) / 2
                c = abs(f) * (MULT * (abs(px - mid) + ex.slippage) + ex.commission)
                cost_o += c; nav -= c; n += 1
                trades.append((s.day, m, i, f, px, mid, c, "trade"))
                pos[i] = pos.get(i, 0.0) + f
                mark[i] = mid
                if abs(pos[i]) < 1e-9:
                    del pos[i], mark[i]
        # 3. hedge fills
        if m in hedges and np.isfinite(und[m]):
            want = hedges.pop(m) if pos else 0.0
            dh = want - hs
            c = abs(dh) * und[m] * ex.hedge_bp / 1e4
            cost_h += c; nav -= c; hs, hF = want, und[m]
        if hs and not pos and np.isfinite(und[m]):  # book gone: drop the hedge now
            c = abs(hs) * und[m] * ex.hedge_bp / 1e4
            cost_h += c; nav -= c; hs = 0.0
        path[m] = nav
        # 4. decisions for m + latency
        if m + ex.latency < flat and nav > 0:
            if strat.active(m):
                legs = strat.on_minute(MinuteContext(s, m, nav, pos, state, past))
                if legs is not None:
                    orders[m + ex.latency] = {int(i): float(q) for i, q in legs.items() if abs(q) > 1e-9}
        # hedge for the book expected at the fill: the order going out now, else the standing target, else what is held.
        # Every new order brings its own hedge; after flat_by only what could not be closed stays hedged.
        t = m + ex.latency
        if he and nav > 0 and t <= s.end and d0 is not None and s.F_age[d0][m] <= 5:
            book = orders.get(t) if m + ex.latency < flat else pos
            new = book is not None and m + ex.latency < flat
            if book is None:
                book = target if target is not None else pos
            if (new or m == flat or m % he == 0) and (book or hs):
                hedges[t] = -book_delta(s, m, book)
    # 5. leftovers
    for i, q in list(pos.items()):
        c = s.contracts.loc[i]
        if c.dte == 0:
            x = max(s.settle - c.strike, 0.0) if c["type"] == "C" else max(c.strike - s.settle, 0.0)
            why = "expiry"
        else:
            x, why = mark[i], "unclosed"
            notes.append(f"{s.root} {s.day.date()}: {q:g} x {c['type']}{c.strike:g} could not be closed, left at last mid")
        d = q * MULT * (x - mark[i]); nav += d; pnl_o += d
        trades.append((s.day, s.end, i, -q, x, x, 0.0, why))
    if hs:
        d = hs * (s.settle - hF); nav += d; pnl_h += d
    path[s.end] = nav
    return dict(nav=nav, path=path, trades=trades, n=n, cost_o=cost_o, cost_h=cost_h, pnl_o=pnl_o, pnl_h=pnl_h,
                low=float(np.nanmin(path)))


@dataclass
class IntradayResult:
    daily: pd.DataFrame
    trades: pd.DataFrame
    path: pd.DataFrame       # NAV every 15 minutes
    summary: dict
    notes: list


def run_intraday(strat, store: MinuteStore, start=None, end=None, nav0: float = 1_000_000.0, ex: Exec = Exec(),
                 progress=None) -> IntradayResult:
    from optbt.metrics.core import summarize
    root = strat.root
    days = [d for d in store.days(root) if (start is None or d >= pd.Timestamp(start)) and (end is None or d <= pd.Timestamp(end))]
    if not days:
        raise ValueError(f"no {root} sessions in the requested range")
    nav, rows, T, P, notes, past = nav0, [], [], [], [], {}
    for k, d in enumerate(days):
        try:
            s = store.session(root, d, getattr(strat, "max_dte", 0))
        except KeyError as e:
            notes.append(str(e)); continue
        if not s.F:
            notes.append(f"{root} {d.date()}: no forward, session skipped"); continue
        n0 = nav
        r = run_session(s, strat, nav, ex, past, notes)
        nav = r["nav"]
        rows.append(dict(day=d, nav=nav, ret=nav / n0 - 1, pnl_options=r["pnl_o"], pnl_hedge=r["pnl_h"], costs=r["cost_o"] + r["cost_h"],
                         cost_options=r["cost_o"], cost_hedge=r["cost_h"], trades=r["n"], worst_intraday=r["low"] / n0 - 1))
        if r["trades"]:
            t = pd.DataFrame(r["trades"], columns=["day", "m", "i", "qty", "price", "mid", "cost", "kind"])
            T.append(t.join(s.contracts, on="i").drop(columns="i"))
        ms = np.arange(0, s.end + 1, 15)
        P.append(pd.Series(r["path"][ms], index=d + pd.Timedelta("9h30min") + pd.to_timedelta(ms, unit="min")))
        strat.end_session(s, past)
        if progress:
            progress(k + 1, len(days))
        if nav <= 0:
            notes.append(f"{d.date()}: NAV exhausted, run stopped"); break
    daily = pd.DataFrame(rows).set_index("day")
    tr = pd.concat(T, ignore_index=True) if T else pd.DataFrame(columns=["day", "m", "qty", "price", "mid", "cost", "kind"])
    sm = summarize(daily.ret, pd.Series(0.0, index=daily.index), trades=int(daily.trades.sum()))
    sm.update(nav_end=float(nav), sessions=len(daily), sessions_traded=int((daily.trades > 0).sum()),
              total_costs=float(daily.costs.sum()), pnl_options=float(daily.pnl_options.sum()), pnl_hedge=float(daily.pnl_hedge.sum()),
              worst_intraday=float(daily.worst_intraday.min()))
    return IntradayResult(daily, tr, pd.concat(P).dropna().to_frame("nav"), sm, notes)
