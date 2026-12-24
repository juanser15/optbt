"""Run a StructureSpec over a price source. One engine for 0DTE, weeklies and longer, on minute quotes or hourly fits.

A source gives `days()`, `expiries(day)` and `view(day, expiries)`; a view gives, on its time grid `m` (minutes after 09:30),
chains, leg paths (mid and half-spread) and forwards. Timing:
- strikes are chosen on what stands at the entry time; the fill is `view.entry_lag` grid steps later (minute data: 1 minute)
- take-profit, stop and touch are checked on every later grid point at mid; the close is filled one grid step after the signal
- take-profit and stop compare mid with mid at entry, so the fill assumption never triggers a rule by itself
- the delta hedge trades the forward of the first expiry: put on and taken off together with the options; in between, decided on a grid
  point and filled `entry_lag` steps later
- market filters use closes before the entry day
- a trade held to expiry settles on the official close; legs with a later expiry are closed at the last quote of that day
- skip rules use only the published calendar, so they are known at entry
P&L in index points per structure, dollars = points x 100 x lots. The account is marked at mid every evening."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from optbt import events
from optbt.pricing.bs import bs_greeks, implied_vol
from optbt.structures.spec import StructureError, StructureSpec

MULT = 100.0


@dataclass
class Trade:
    id: int
    day: pd.Timestamp
    m: int
    legs: list                     # (expiry, type, strike)
    qty: np.ndarray
    px: np.ndarray                 # fill prices
    lots: float
    F0: float
    premium: float                 # + credit received, - debit paid, points, at fill prices
    end: pd.Timestamp = None       # first expiry
    max_loss: float = np.nan       # points, before fees
    mark: np.ndarray = None
    fees: float = 0.0              # points per structure
    done: dict = field(default_factory=dict)
    ref: float = 0.0               # premium at mid at entry
    h: float = 0.0                 # hedge: units of the forward held per structure
    hcash: float = 0.0             # hedge cash in points, costs included
    hF: float = 0.0                # last forward used to mark the hedge
    hn: int = 0                    # hedge trades
    hday: object = None
    hm: int = -10 ** 6             # minute of the last interval hedge

    @property
    def hedge(self) -> float:
        return self.hcash + self.h * self.hF


def payoff_min(legs, qty) -> float:
    """lowest expiry value of the package (points) over all closes; -inf when unbounded"""
    K = np.array([l[2] for l in legs], float)
    ty = np.array([l[1] for l in legs])
    if qty[ty == "C"].sum() < 0:
        return -np.inf
    S = np.r_[0.0, np.unique(K)]
    v = np.where(ty == "C", np.maximum(S[:, None] - K, 0), np.maximum(K - S[:, None], 0)) @ qty
    return float(v.min())


def pick_expiry(exps, day, target, lo, hi):
    d = np.array([(e - day).days for e in exps])
    ok = (d >= lo) & (d <= hi)
    if not ok.any():
        return None
    ix = np.where(ok)[0]
    return exps[ix[np.argmin(np.abs(d[ix] - target))]]


def pick_legs(spec: StructureSpec, view, j, exp_of):
    """-> [(expiry, type, strike)] on the quotes standing at grid point j, or None"""
    out, chains = [], {}
    for l in spec.legs:
        e = exp_of[l.dte]
        if e not in chains:
            chains[e] = view.chain(e, j)
        c, F = chains[e], view.forward(e)[j]
        if c is None or c.empty or not np.isfinite(F):
            return None
        c = c[c["type"] == l.type]
        if c.empty:
            return None
        K = c.strike.to_numpy(float)
        if l.by == "delta":
            d = np.abs(c.delta.to_numpy(float))
            if not np.isfinite(d).any() or np.nanmin(np.abs(d - l.value)) > max(0.05, 0.5 * l.value):
                return None                                          # nothing near the asked delta is quoted
            k = K[np.nanargmin(np.abs(d - l.value))]
        elif l.by in ("pct", "points"):
            t = F * (1 + l.value / 100) if l.by == "pct" else F + l.value
            k = K[np.argmin(np.abs(K - t))]
        else:
            k0 = out[l.ref][2]
            off = l.value if l.by == "offset" else l.value / 100 * F
            K = K[K > k0] if off > 0 else K[K < k0]
            if len(K) == 0:
                return None
            k = K[np.argmin(np.abs(K - (k0 + off)))]
        out.append((e, l.type, float(k)))
    return out


def _close(t: Trade, view, j, spec, why):
    mid, hs = view.path(t.legs)
    x = mid[:, j] - np.sign(t.qty) * spec.spread_frac * hs[:, j]     # selling longs below mid, buying shorts above
    x = np.maximum(x, 0.0)
    t.fees += np.abs(t.qty).sum() * spec.commission / MULT
    t.done = dict(day=view.day, m=int(view.m[j]), px=x, why=why, F=float(view.forward(t.legs[0][0])[j]))


def _step(t: Trade, view, spec: StructureSpec, j0: int):
    """advance an open trade through the rest of this day's grid, starting after grid point j0 (-1 = from the open)"""
    mid, hs = view.path(t.legs)
    n = len(view.m)
    ok = np.isfinite(mid).all(0)
    left = (t.end - view.day).days
    js = np.arange(n)
    sig, why = n, None
    live = (js > j0) & ok
    pnl = t.qty @ np.where(np.isfinite(mid), mid, 0.0) + t.ref       # points, mid versus mid at entry
    ref = abs(t.ref)
    if spec.take_profit > 0 and ref > 0:
        h = np.where(live & (pnl >= spec.take_profit * ref))[0]
        if len(h) and h[0] < sig:
            sig, why = h[0], "take profit"
    if spec.stop_loss > 0 and ref > 0:
        h = np.where(live & (pnl <= -spec.stop_loss * ref))[0]
        if len(h) and h[0] < sig:
            sig, why = h[0], "stop"
    if spec.touch:
        F = view.forward(t.legs[0][0])
        hit = np.zeros(n, bool)
        for (e, ty, k), q in zip(t.legs, t.qty):
            if q < 0:
                with np.errstate(invalid="ignore"):
                    hit |= (F >= k) if ty == "C" else (F <= k)
        h = np.where((js > j0) & hit)[0]
        if len(h) and h[0] < sig:
            sig, why = h[0], "touch"
    fill = sig + 1
    if spec.exit_mode == "time" and left <= spec.exit_dte:
        tj = int(np.searchsorted(view.m, min(spec.exit_m, view.m[-1])))
        if max(tj, j0 + 1) <= fill:
            fill, why = max(tj, j0 + 1), "time"
    if why is not None:
        c = np.where(ok & (js >= fill))[0]
        if len(c):
            return _close(t, view, c[0], spec, why)
    if view.day >= t.end:                                            # expiry
        x = np.zeros(len(t.legs))
        for i, (e, ty, k) in enumerate(t.legs):
            if e <= view.day:
                x[i] = max(view.settle - k, 0) if ty == "C" else max(k - view.settle, 0)
            else:
                v = np.where(np.isfinite(mid[i]))[0]
                x[i] = max(mid[i, v[-1]] - np.sign(t.qty[i]) * spec.spread_frac * hs[i, v[-1]], 0) if len(v) else t.mark[i]
                t.fees += abs(t.qty[i]) * spec.commission / MULT
        t.done = dict(day=view.day, m=int(view.m[-1]), px=x, why="expiry", F=float(view.settle))
        return
    for i in range(len(t.legs)):
        v = np.where(np.isfinite(mid[i]) & (js > j0))[0]
        if len(v):
            t.mark[i] = mid[i, v[-1]]


def leg_delta(view, leg) -> np.ndarray:
    """delta of one option along the day's grid, implied vol backed out of its own mid; NaN without a price"""
    memo = getattr(view, "deltas", None)
    if memo is not None and leg in memo:
        return memo[leg]
    e, ty, k = leg
    p, F, T = view.path([leg])[0][0], np.asarray(view.forward(e), float), np.asarray(view.tau(e), float)
    ok = np.isfinite(p) & np.isfinite(F) & (T > 0)
    d = np.full(len(F), np.nan)
    if ok.any():
        tt, kk = np.full(ok.sum(), ty), np.full(ok.sum(), float(k))
        iv = implied_vol(p[ok], F[ok], kk, T[ok], 0.0, 0.0, tt, iters=45)
        g = bs_greeks(F[ok], kk, T[ok], np.where(np.isfinite(iv), iv, 0.2), 0.0, 0.0, tt)["delta"]
        itm = np.where(ty == "C", F[ok] > k, F[ok] < k) * (1.0 if ty == "C" else -1.0)
        d[ok] = np.where(np.isfinite(iv), g, itm)                    # no time value left: 0 or 1
    if memo is not None:
        memo[leg] = d
    return d


def package_delta(t: Trade, view) -> np.ndarray:
    return sum(q * leg_delta(view, l) for l, q in zip(t.legs, t.qty))


def _hedge(t: Trade, view, spec: StructureSpec, j0: int):
    """run the delta hedge of this day from grid point j0 (entry) or the open (-1) to the close of the trade or of the day"""
    F, m = np.asarray(view.forward(t.end), float), view.m
    n = len(m)
    stop = n
    if t.done and t.done["why"] != "expiry":
        stop = int(np.searchsorted(m, t.done["m"]))
    D, fin = package_delta(t, view), np.isfinite(F)

    def trade(dq, px):
        t.hcash -= dq * px + abs(dq) * spec.hedge_cost
        t.h += dq
        t.hn += 1

    j = max(j0, 0)
    first = j0 >= 0                                                  # always hedged at entry
    while j < stop:
        ok = (np.arange(n) >= j) & np.isfinite(D)
        if not first:
            if spec.hedge == "band":
                ok &= np.abs(D + t.h) > spec.hedge_band
            elif spec.hedge == "interval":
                ok &= np.ones(n, bool) if t.hday != view.day else m >= t.hm + spec.hedge_every
            else:
                ok &= (m >= min(spec.hedge_m, m[-1])) if t.hday != view.day else False
        c = np.where(ok[:stop])[0]
        if not len(c):
            break
        s = int(c[0])
        f = np.where(fin & (np.arange(n) >= s + (0 if first else view.entry_lag)))[0]
        if not len(f) or f[0] >= stop:
            break
        if abs(D[s] + t.h) > 1e-6:
            trade(-D[s] - t.h, F[f[0]])
        if spec.hedge != "daily" or not first or m[s] >= spec.hedge_m:
            t.hday, t.hm = view.day, int(m[s])
        first, j = False, max(int(f[0]), s + 1)
    g = np.where(fin[:min(stop + 1, n)])[0]
    if len(g) and (j0 < 0 or g[-1] >= j0):
        t.hF = float(F[g[-1]])
    if t.done:
        if t.done["why"] == "expiry":
            t.hF = float(view.settle)
        if abs(t.h) > 1e-9:
            trade(-t.h, t.hF)


class DayCache:
    """one day of a source, read once and shared by many specs"""

    def __init__(self, src):
        self.src, self.day, self.v, self.e = src, None, {}, None

    def days(self):
        return self.src.days()

    def settlement(self, expiry):
        return self.src.settlement(expiry)

    def _new(self, day):
        if day != self.day:
            self.day, self.v, self.e = day, {}, None

    def expiries(self, day):
        self._new(day)
        if self.e is None:
            self.e = self.src.expiries(day)
        return self.e

    def view(self, day, expiries):
        self._new(day)
        k = tuple(expiries)
        if k not in self.v:
            self.v[k] = _Memo(self.src.view(day, expiries))
        return self.v[k]


class _Memo:
    def __init__(self, v):
        self._v, self._ch, self._p, self.deltas = v, {}, {}, {}

    def __getattr__(self, k):
        return getattr(self._v, k)

    def chain(self, e, j):
        if (e, j) not in self._ch:
            self._ch[e, j] = self._v.chain(e, j)
        return self._ch[e, j]

    def path(self, legs):
        for l in legs:
            if l not in self._p:
                self._p[l] = tuple(x[0] for x in self._v.path([l]))
        return np.array([self._p[l][0] for l in legs]), np.array([self._p[l][1] for l in legs])


@dataclass
class StructureResult:
    trades: pd.DataFrame
    daily: pd.DataFrame        # ret, nav, open
    contrib: pd.DataFrame      # day x trade id: return contributed that day
    notes: list


def run_structure(spec: StructureSpec, source, start=None, end=None, nav0: float = 1e6, progress=None, market=None) -> StructureResult:
    return run_many([spec], source, start, end, nav0, progress, market, cache=False)[0]


def run_many(specs, source, start=None, end=None, nav0: float = 1e6, progress=None, market=None, cache=True) -> list:
    """many specs over the same days, side by side, so each day is read once. Same results as one by one."""
    days = [d for d in source.days() if (start is None or d >= pd.Timestamp(start)) and (end is None or d <= pd.Timestamp(end))]
    if not days:
        raise StructureError("start", "no data in that date range")
    src = DayCache(source) if cache else source
    G = [_walk(s, src, days, nav0, market) for s in specs]
    for g in G:
        next(g)
    for n, day in enumerate(days):
        for g in G:
            g.send(day)
        if progress:
            progress(n + 1, len(days))
    return [g.send(None) for g in G]


def _walk(spec: StructureSpec, source, days, nav0, market):
    """coroutine: send one session at a time, then None to get the StructureResult"""
    if spec.filters or spec.when:
        if market is None:
            raise StructureError("filters", "no market data loaded for the filters")
        for r in spec.filters + spec.when:
            market.value(r.var, days[0], r.n)
    nav, live, rows, daily, contrib, notes, tid, miss = nav0, [], [], [], [], [], 0, {}
    legs_dte = {l.dte for l in spec.legs}
    while True:
        day = yield
        if day is None:
            break
        exps = source.expiries(day)
        want, ev = {}, events.on(day)
        why_not = None
        if spec.weekdays and day.weekday() not in spec.weekdays:
            why_not = "weekday"
        else:
            for d in legs_dte:
                want[d] = pick_expiry(exps, day, spec.dte, spec.dte_min, spec.dte_max) if d is None else \
                    pick_expiry(exps, day, d, max(d - 5, 0), d + 5)
            if any(v is None for v in want.values()):
                why_not = "no expiry in the range"
            else:
                last = min(want.values())
                hit = events.on(day, spec.skip_events) if spec.skip_scope == "entry" else events.between(day, last, spec.skip_events)
                span = [day] if spec.skip_scope == "entry" else pd.date_range(day, last)
                if hit:
                    why_not = "skipped: " + "+".join(hit)
                elif spec.skip_dates and any(x in spec.skip_dates for x in span):
                    why_not = "skipped: your dates"
                elif spec.filters:
                    why_not = market.passes(spec.filters, day)
        if why_not or nav <= 0:
            want = {}
        day_pnl = {}
        for t in live:
            if t.end < day:                                          # the expiry session is missing from the data
                S = source.settlement(t.end)
                if not np.isfinite(S):
                    notes.append(f"trade {t.id}: no official value for {t.end.date()}, left at its last mark")
                x = np.array([(max(S - k, 0) if ty == "C" else max(k - S, 0)) if e == t.end and np.isfinite(S) else m for (e, ty, k), m in zip(t.legs, t.mark)])
                b = t.qty @ t.mark + t.hedge
                later = np.array([e > t.end for e, _, _ in t.legs])
                fee = np.abs(t.qty[later]).sum() * spec.commission / MULT
                t.fees += fee
                t.done = dict(day=t.end, m=390, px=x, why="expiry", F=S)
                if t.h:
                    t.hF = S if np.isfinite(S) else t.hF
                    t.hcash += t.h * t.hF - abs(t.h) * spec.hedge_cost
                    t.h, t.hn = 0.0, t.hn + 1
                day_pnl[t.id] = (t.qty @ x + t.hedge - b - fee) * MULT * t.lots
        gone = [t for t in live if t.done]
        live = [t for t in live if not t.done]
        need = {l[0] for t in live for l in t.legs} | set(want.values())
        if need:
            try:
                view = source.view(day, sorted(need))
            except KeyError as e:
                notes.append(str(e)); view = None
            if view is not None:
                before = {t.id: t.qty @ t.mark + t.hedge for t in live}
                for t in live:
                    _step(t, view, spec, -1)
                    if spec.hedge != "none":
                        _hedge(t, view, spec, -1)
                if want:
                    j = int(np.searchsorted(view.m, spec.entry_m))
                    busy = sum(1 for t in live if not t.done or (t.done["day"] == day and t.done["m"] > spec.entry_m))
                    jf = j + view.entry_lag
                    if busy >= spec.max_open:
                        why_not = "position already open"
                    elif jf >= len(view.m) - 1:
                        why_not = "entry after the close"
                    else:
                        legs = pick_legs(spec, view, j, want)
                        px = None
                        if legs:
                            mid, hs = view.path(legs)
                            q = np.array([l.qty for l in spec.legs], float)
                            c = np.where(np.isfinite(mid).all(0) & (np.arange(len(view.m)) >= jf))[0]
                            if len(c) and c[0] <= jf + 4 * view.entry_lag:
                                jf = c[0]
                                px = np.maximum(mid[:, jf] + np.sign(q) * spec.spread_frac * hs[:, jf], 0)
                        if px is None:
                            why_not = "no quotes at entry"
                        else:
                            prem = float(-(q @ px))
                            fee = np.abs(q).sum() * spec.commission / MULT
                            ml = -(payoff_min(legs, q) + prem) if len({l[0] for l in legs}) == 1 else np.nan
                            F0 = float(view.forward(legs[0][0])[jf])
                            if spec.size_kind == "max_loss":
                                if not np.isfinite(ml):
                                    raise StructureError("size", "this structure can lose without limit: size it by notional or contracts")
                                risk = ml + fee
                                lots = nav * spec.size / 100 / (risk * MULT) if risk > 0.01 else 0.0
                            else:
                                lots = nav * spec.size / 100 / (F0 * MULT) if spec.size_kind == "notional" else spec.size
                            if spec.when and market.passes(spec.when, day) is None:
                                lots *= spec.when_mult
                            if spec.min_credit and prem < spec.min_credit or spec.min_credit_pct and not (prem > 0 and prem / (prem + max(ml, 0)) * 100 >= spec.min_credit_pct):
                                why_not = "credit below the minimum"
                            elif lots <= 0:
                                why_not = "no risk to size (arbitrage-looking quotes)"
                            else:
                                tid += 1
                                t = Trade(tid, day, int(view.m[jf]), legs, q, px, lots, F0, prem, min(l[0] for l in legs), ml, px.copy(), fee, ref=float(-(q @ mid[:, jf])), hF=F0)
                                before[t.id] = float(q @ px)
                                _step(t, view, spec, jf)
                                if spec.hedge != "none":
                                    _hedge(t, view, spec, jf)
                                live.append(t)
                fee0 = {}
                for t in live:
                    v = t.qty @ (t.done["px"] if t.done else t.mark) + t.hedge
                    f = t.fees - getattr(t, "_paid", 0.0)
                    t._paid = t.fees
                    day_pnl[t.id] = (v - before[t.id] - f) * MULT * t.lots
        if why_not and why_not != "weekday":
            miss[why_not] = miss.get(why_not, 0) + 1
        for t in gone + [t for t in live if t.done]:
            pts = float(t.qty @ (t.done["px"] - t.px)) - t.fees + t.hedge
            rows.append(dict(id=t.id, entry=t.day, entry_m=t.m, exit=t.done["day"], exit_m=t.done["m"], why=t.done["why"], expiry=t.end,
                             dte=(t.end - t.day).days, legs=" ".join(f"{q:+g}{ty}{k:g}" + (f"@{e:%m%d}" if e != t.end else "") for (e, ty, k), q in zip(t.legs, t.qty)),
                             spot=t.F0, spot_exit=t.done["F"], move=t.done["F"] - t.F0, premium=t.premium, max_loss=t.max_loss, lots=t.lots, points=pts, hedge_points=t.hedge, hedges=t.hn,
                             pnl=pts * MULT * t.lots, events="+".join(events.on(t.day)), events_life="+".join(events.between(t.day, t.end))))
        live = [t for t in live if not t.done]
        p = sum(day_pnl.values())
        contrib += [(day, i, v / nav) for i, v in day_pnl.items()]
        r = p / nav if nav > 0 else 0.0
        nav += p
        daily.append((day, r, nav, len(live)))
    if live:
        notes.append(f"{len(live)} trade(s) still open on the last day: marked at mid, not in the trade list")
    notes += [f"{v} days without a trade: {k}" for k, v in sorted(miss.items(), key=lambda x: -x[1])]
    D = pd.DataFrame(daily, columns=["day", "ret", "nav", "open"]).set_index("day")
    T = pd.DataFrame(rows)
    C = pd.DataFrame(contrib, columns=["day", "id", "ret"])
    if len(T):
        T["ret"] = T.id.map(C.groupby("id").ret.sum())
    yield StructureResult(T, D, C, notes)


def sortino(r) -> float:
    """mean over the downside deviation (root mean square of the negative days, all days counted), annualized"""
    dn = float(np.sqrt((np.minimum(r, 0) ** 2).mean()))
    return float(r.mean()) / dn * 252 ** .5 if dn > 0 else np.nan


# ---- analysis --------------------------------------------------------------------------------------------------------
def stats(r: pd.Series) -> dict:
    """daily returns -> CAGR, Sharpe and Sortino (no cash rate subtracted), vol, max drawdown, skew; 252 days a year"""
    r = r.astype(float)
    e = np.r_[1.0, (1 + r).cumprod()]
    sd = r.std()
    return dict(days=len(r), total=e[-1] - 1, cagr=(e[-1] ** (252 / len(r)) - 1) if e[-1] > 0 else -1.0, sharpe=r.mean() / sd * 252 ** .5 if sd > 0 else np.nan, sortino=sortino(r),
                vol=sd * 252 ** .5, max_dd=float((e / np.maximum.accumulate(e) - 1).min()), skew=float(r.skew()))


def without(res: StructureResult, ids) -> pd.Series:
    """daily returns with some trades taken out (their days stay in the sample, flat)"""
    c = res.contrib[res.contrib.id.isin(set(ids))].groupby("day").ret.sum()
    return res.daily.ret.sub(c, fill_value=0.0)


def trade_stats(t: pd.DataFrame) -> dict:
    if t.empty:
        return dict(trades=0)
    full = t.points <= -0.98 * t.max_loss if t.max_loss.notna().any() else pd.Series(False, index=t.index)
    return dict(trades=len(t), win=float((t.points > 0).mean()), avg_points=float(t.points.mean()), sum_points=float(t.points.sum()),
                avg_premium=float(t.premium.mean()), avg_hedge=float(t.hedge_points.mean()) if "hedge_points" in t else 0.0, full_losses=int(full.sum()), avg_move=float(t.move.abs().mean()), worst=float(t.ret.min()), best=float(t.ret.max()))


def worst(t: pd.DataFrame, n: int) -> pd.DataFrame:
    """n worst trades by return; ties (full losses) ranked by the size of the move"""
    return t.assign(_r=t.ret.round(6), _m=t.move.abs() / t.spot).sort_values(["_r", "_m"], ascending=[True, False]).head(n).drop(columns=["_r", "_m"])


def by_event(t: pd.DataFrame, scope="entry") -> dict:
    c = "events" if scope == "entry" else "events_life"
    out = {"all": trade_stats(t)}
    for k in events.EVENTS:
        out[k] = trade_stats(t[t[c].str.split("+").map(lambda x: k in x)])
    out["no event"] = trade_stats(t[t[c] == ""])
    return out
