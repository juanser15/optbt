"""Target-position engine for signal-driven and relative-value option strategies across several underlyings and tenors.

Each session close t:
  1. mark held contracts at the day's price (stale mark if no trade; expired contracts settle at intrinsic vs spot);
  2. trade to the targets decided at the previous close, at today's price (look-ahead safe: decide t, fill t+1);
     a contract with no trade today is not filled and is retried the next session;
  3. delta-hedge each underlying to zero with the spot proxy (optional);
  4. hand the strategy today's chains; its returned legs become the targets for the next session.

Units: qty in contracts (positive long, multiplier 100), P&L in dollars, NAV starts at `nav0` and earns no interest
(returns are excess over cash). Costs: half-spread fraction of premium by |delta| bucket, per root when a cost table
is given, plus commission per contract and hedge cost in bp of traded notional.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from pathlib import Path

import numpy as np
import pandas as pd

MULT = 100.0
Key = tuple  # (root, expiry: pd.Timestamp, type 'C'/'P', strike)


@dataclass(frozen=True)
class Leg:
    root: str
    expiry: pd.Timestamp
    type: str
    strike: float
    qty: float
    tag: str = ""

    @property
    def key(self) -> Key:
        return (self.root, pd.Timestamp(self.expiry), self.type, float(self.strike))


@dataclass
class CostModel:
    """Half-spread as a fraction of premium by |delta| bucket: body >= 0.35, shoulder 0.15-0.35, wing < 0.15."""
    body: float = 0.02
    shoulder: float = 0.04
    wing: float = 0.08
    min_half_spread: float = 0.005   # $ per share (half a penny tick)
    commission: float = 0.65         # $ per contract
    hedge_bp: float = 1.0            # bp of traded underlying notional
    per_root: dict = field(default_factory=dict)  # root -> dict(body=, shoulder=, wing=)
    per_tenor: dict = field(default_factory=dict)  # root -> [(max calendar dte, dict(body=, shoulder=, wing=)), ...]

    @classmethod
    def from_table(cls, path: str, scale: float = 1.0, **kw) -> "CostModel":
        t = pd.read_parquet(path)
        pr = {r.root: dict(body=r.body * scale, shoulder=r.shoulder * scale, wing=r.wing * scale)
              for r in t.itertuples() if np.isfinite([r.body, r.shoulder, r.wing]).all()}
        # standing quotes by tenor (tools/build_minute_costs.py) where minute data exists; they are wider than the
        # trade-conditional table above, which only sees moments when somebody traded
        pt, tf = {}, Path(path).with_name("costs_tenor_2026.parquet")
        if tf.exists():
            for r, g in pd.read_parquet(tf).groupby("root"):
                pt[r] = [(int(x.tenor), dict(body=x.body * scale, shoulder=x.shoulder * scale, wing=x.wing * scale))
                         for x in g.sort_values("tenor").itertuples()]
        return cls(per_root=pr, per_tenor=pt, **kw)

    def half_spread(self, root: str, price: float, delta: float, dte: int | None = None) -> float:
        tab = self.per_tenor.get(root)
        if tab and dte is not None:   # tenors beyond the last bucket use it
            c = next((c for m, c in tab if dte <= m), tab[-1][1])
        else:
            c = self.per_root.get(root, dict(body=self.body, shoulder=self.shoulder, wing=self.wing))
        a = abs(delta) if np.isfinite(delta) else 0.5
        f = c["body"] if a >= 0.35 else c["shoulder"] if a >= 0.15 else c["wing"]
        return max(f * price, self.min_half_spread)


class Context:
    """What a strategy sees at the close of `day`: today's chains for its roots, NAV and positions. No future data."""

    def __init__(self, day, chains: dict[str, pd.DataFrame], nav: float, positions: dict, spots: dict):
        self.day, self.chains, self.nav, self.positions, self.spots = pd.Timestamp(day), chains, nav, positions, spots

    def chain(self, root: str) -> pd.DataFrame:
        return self.chains.get(root, _EMPTY)

    def spot(self, root: str) -> float:
        return self.spots.get(root, np.nan)

    def expiry(self, root: str, dte: int, min_td: int = 1):
        """Listed expiry whose calendar DTE is closest to `dte` (with at least `min_td` trading days)."""
        c = self.chain(root)
        c = c[(c.td >= min_td) & c.iv.notna()]
        if c.empty:
            return None
        ex = pd.Series(c.expiry.unique())
        return ex.iloc[((ex - self.day).dt.days - dte).abs().argmin()]

    def pick(self, root: str, expiry, type: str, delta: float | None = None, strike: float | None = None):
        """Row of `root` at `expiry` for a call/put closest to |delta| (or to `strike`, or ATM if neither)."""
        c = self.chain(root)
        c = c[(c.expiry == expiry) & (c["type"] == type) & c.iv.notna()]
        if c.empty:
            return None
        if delta is not None:
            i = (c.delta.abs() - abs(delta)).abs().idxmin()
        else:
            k = c.F.iloc[0] if strike is None else strike
            i = (c.strike - k).abs().idxmin()
        return c.loc[i]

    def straddle(self, root: str, dte: int, min_td: int = 1):
        """(call, put) at the common strike nearest the forward, at the expiry nearest `dte`; None if missing."""
        e = self.expiry(root, dte, min_td)
        if e is None:
            return None
        c = self.chain(root)
        c = c[(c.expiry == e) & c.iv.notna()]
        both = c.groupby("strike")["type"].nunique()
        ks = both[both == 2].index
        if len(ks) == 0:
            return None
        F = c.F.iloc[0]
        k = ks[np.abs(np.asarray(ks) - F).argmin()]
        cc = c[(c.strike == k) & (c["type"] == "C")].iloc[0]
        pp = c[(c.strike == k) & (c["type"] == "P")].iloc[0]
        return cc, pp

    def atm_iv(self, root: str, dte: int) -> float:
        """ATM implied vol at `dte` calendar days: total variance interpolated between the two bracketing expiries."""
        c = self.chain(root)
        c = c[c.iv.notna() & (c.td >= 2)]
        if c.empty:
            return np.nan
        c = c.assign(dist=(np.log(c.strike / c.F)).abs())
        atm = c.sort_values("dist").groupby("expiry").head(4).groupby("expiry").agg(iv=("iv", "median"), T=("T", "first"))
        atm = atm[atm.iv.between(0.01, 3.0)]
        if atm.empty:
            return np.nan
        d = np.asarray((atm.index - self.day).days, float)
        w = atm.iv.to_numpy() ** 2 * atm["T"].to_numpy()
        if dte <= d.min():
            return float(atm.iv.iloc[d.argmin()])
        if dte >= d.max():
            return float(atm.iv.iloc[d.argmax()])
        i = np.searchsorted(d, dte)
        x = (dte - d[i - 1]) / (d[i] - d[i - 1])
        Ti = atm["T"].to_numpy()
        T = Ti[i - 1] + x * (Ti[i] - Ti[i - 1])
        return float(np.sqrt((w[i - 1] + x * (w[i] - w[i - 1])) / T))

    @staticmethod
    def leg(row, qty: float, tag: str = "") -> Leg:
        return Leg(row.root, row.expiry, row["type"], float(row.strike), float(qty), tag)


_EMPTY = pd.DataFrame(columns=["day", "root", "expiry", "type", "strike", "ref", "F", "spot", "td", "T", "iv",
                               "delta", "gamma", "vega"])


@dataclass
class RVResult:
    daily: pd.DataFrame
    trades: pd.DataFrame
    tags: pd.DataFrame
    summary: dict
    notes: list


class _Days:
    """One session at a time out of a day-sorted panel, as slices instead of a second copy of the data."""

    def __init__(self, p: pd.DataFrame, start, end):
        d = p.day.to_numpy()
        if len(d) and (d[1:] < d[:-1]).any():
            p = p.sort_values("day", kind="stable")
            d = p.day.to_numpy()
        lo = 0 if start is None else int(np.searchsorted(d, np.datetime64(pd.Timestamp(start))))
        hi = len(d) if end is None else int(np.searchsorted(d, np.datetime64(pd.Timestamp(end)), "right"))
        u, i = np.unique(d[lo:hi], return_index=True)
        e = np.r_[i[1:], hi - lo]
        self.p, self.at = p, {pd.Timestamp(x): (lo + a, lo + b) for x, a, b in zip(u, i, e)}

    def get(self, day, default):
        ab = self.at.get(day)
        return default if ab is None else self.p.iloc[ab[0]:ab[1]]


def _model(k: Key, day, chain: pd.DataFrame, spot: float, iv: float | None) -> tuple[float, float]:
    """(price, delta) of contract k today from its last implied vol (else the nearest strike's of that expiry today)."""
    from optbt.pricing.bs import bs_greeks, bs_price
    from optbt.rv.store import trading_days
    e = chain[chain.expiry == k[1]]
    F = float(e.F.iloc[0]) if len(e) else spot
    ok = e[np.isfinite(e.iv.to_numpy(float))] if len(e) else e
    if len(ok):   # today's smile beats yesterday's level
        iv = float(ok.iv.iloc[int((ok.strike - k[3]).abs().to_numpy().argmin())])
    iv = 0.2 if iv is None or not np.isfinite(iv) else iv
    T = max(int(trading_days(pd.Series([day]), pd.Series([k[1]]))[0]), 1) / 252.0
    ty = np.array([k[2]])
    p = float(np.atleast_1d(bs_price(np.array([F]), np.array([k[3]]), np.array([T]), np.array([iv]), 0.0, 0.0, ty))[0])
    d = float(np.atleast_1d(bs_greeks(np.array([F]), np.array([k[3]]), np.array([T]), np.array([iv]), 0.0, 0.0, ty)["delta"])[0])
    intr = max(spot - k[3], 0.0) if k[2] == "C" else max(k[3] - spot, 0.0)
    return max(p, intr), d


def run(strategy, panels: dict[str, pd.DataFrame], start=None, end=None, nav0: float = 1_000_000.0,
        costs: CostModel | None = None, hedge: bool = True) -> RVResult:
    from optbt.metrics.core import summarize
    costs = costs or CostModel()
    roots = list(strategy.roots)
    frames = {r: _Days(panels[r], start, end) for r in roots}
    days = sorted(set().union(*[set(f.at) for f in frames.values()]))
    if not days:
        raise ValueError("no sessions in the requested range for " + ",".join(roots))

    pos: dict[Key, float] = {}
    tag_of: dict[Key, str] = {}
    mark: dict[Key, float] = {}
    stale: dict[Key, int] = {}
    hedge_sh: dict[str, float] = {r: 0.0 for r in roots}
    last_spot: dict[str, float] = {}
    last_iv: dict[Key, float] = {}
    n_model = 0
    target: dict[Key, float] | None = None
    target_tag: dict[Key, str] = {}
    nav = nav0
    rows, trades, tagrows, notes = [], [], [], []

    for day in days:
        today = {r: frames[r].get(day, _EMPTY) for r in roots}
        px = {}
        for r, c in today.items():
            if len(c):
                px.update({(r, e, t, k): (p, dl) for r, e, t, k, p, dl in
                           zip(c.root, c.expiry, c["type"], c.strike, c.ref, c.delta)})
                for k_, iv_ in zip(zip(c.root, c.expiry, c["type"], c.strike), c.iv):
                    if k_ in pos and np.isfinite(iv_):
                        last_iv[k_] = float(iv_)
        spots = {r: float(c.spot.iloc[0]) for r, c in today.items() if len(c)}
        divs = {r: float(c["div"].iloc[0]) if "div" in c else 0.0 for r, c in today.items() if len(c)}
        # a held contract without a price today is marked and hedged on a model: Black-76 at its last implied vol
        model = {}
        for k in pos:
            if k not in px and k[0] in spots and k[1] > day:
                model[k] = _model(k, day, today[k[0]], spots[k[0]], last_iv.get(k))
        split = {r for r, c in today.items() if len(c) and bool(c.split.iloc[0])}
        pnl_tag: dict[str, float] = {}
        opt_pnl = hedge_pnl = cost = 0.0

        # 1. marks, expiries, hedge P&L
        for k in list(pos):
            r, e, t, K = k
            q = pos[k]
            if e <= day:
                S = spots.get(r, last_spot.get(r, np.nan))
                new = max(0.0, (S - K) if t == "C" else (K - S))
                if r in split:
                    new = mark[k]
                    notes.append(f"{day.date()} {r}: split flagged, {k} closed at last mark")
                d = q * MULT * (new - mark[k])
                opt_pnl += d
                pnl_tag[tag_of[k]] = pnl_tag.get(tag_of[k], 0.0) + d
                trades.append(dict(day=day, root=r, expiry=e, type=t, strike=K, qty=-q, price=new, cost=0.0,
                                   tag=tag_of[k], kind="expiry"))
                del pos[k], mark[k], tag_of[k]
                stale.pop(k, None)
                continue
            if k in px and r not in split:
                new = float(px[k][0])
                stale[k] = 0
            elif k in model and r not in split:
                new = model[k][0]
                stale[k] = stale.get(k, 0) + 1
                n_model += 1
            else:
                new = mark[k]
                stale[k] = stale.get(k, 0) + 1
            d = q * MULT * (new - mark[k])
            opt_pnl += d
            pnl_tag[tag_of[k]] = pnl_tag.get(tag_of[k], 0.0) + d
            mark[k] = new
        for r in roots:
            if r in spots and r in last_spot and r not in split:
                d = hedge_sh[r] * (spots[r] - last_spot[r] + divs[r])
                hedge_pnl += d
                pnl_tag[f"hedge:{r}"] = pnl_tag.get(f"hedge:{r}", 0.0) + d
            if r in split:
                hedge_sh[r] = 0.0
                for k in [k for k in pos if k[0] == r]:  # flatten the root at last marks
                    trades.append(dict(day=day, root=r, expiry=k[1], type=k[2], strike=k[3], qty=-pos[k],
                                       price=mark[k], cost=0.0, tag=tag_of[k], kind="split"))
                    del pos[k], mark[k], tag_of[k]
                notes.append(f"{day.date()} {r}: split flagged, root flattened")

        # 2. trade to targets decided at the previous close
        n_trades = 0
        if target is not None:
            target = {k: q for k, q in target.items() if k[1] > day}  # expired targets are dropped, never re-bought
            for k in set(target) | set(pos):
                want = target.get(k, 0.0)
                have = pos.get(k, 0.0)
                dq = want - have
                if abs(dq) < 1e-9:
                    continue
                if k not in px or k[0] in split:
                    continue  # no trade today: retried next session
                p, dl = px[k]
                c = abs(dq) * (MULT * costs.half_spread(k[0], p, dl, (k[1] - day).days) + costs.commission)
                cost += c
                tg = target_tag.get(k, tag_of.get(k, ""))
                pnl_tag[tg] = pnl_tag.get(tg, 0.0) - c
                trades.append(dict(day=day, root=k[0], expiry=k[1], type=k[2], strike=k[3], qty=dq, price=p, cost=c,
                                   tag=tg, kind="trade"))
                n_trades += 1
                if abs(want) < 1e-9:
                    pos.pop(k, None); mark.pop(k, None); tag_of.pop(k, None)
                else:
                    pos[k], mark[k], tag_of[k] = want, float(p), tg

        # 3. delta hedge per root with today's greeks
        delta_sh = {r: 0.0 for r in roots}
        vega_r = {r: 0.0 for r in roots}
        for k, q in pos.items():
            dl = px[k][1] if k in px else np.nan
            if not np.isfinite(dl) and k[0] in spots:
                m_ = model.get(k) or _model(k, day, today[k[0]], spots[k[0]], last_iv.get(k))
                dl = m_[1]
            if np.isfinite(dl):
                delta_sh[k[0]] += q * MULT * dl
        for r, c in today.items():
            if len(c):
                v = c.set_index(["expiry", "type", "strike"]).vega
                for k, q in pos.items():
                    if k[0] == r and (k[1], k[2], k[3]) in v.index:
                        vega_r[r] += q * MULT * float(v.loc[(k[1], k[2], k[3])]) / 100.0  # $ per vol point
        for r in roots:
            if r not in spots:
                continue
            want = -delta_sh[r] if hedge else 0.0
            dh = want - hedge_sh[r]
            if abs(dh) > 1e-9:
                c = abs(dh) * spots[r] * costs.hedge_bp / 1e4
                cost += c
                pnl_tag[f"hedge:{r}"] = pnl_tag.get(f"hedge:{r}", 0.0) - c
                hedge_sh[r] = want
            last_spot[r] = spots[r]

        nav += opt_pnl + hedge_pnl - cost
        rows.append(dict(day=day, nav=nav, pnl_options=opt_pnl, pnl_hedge=hedge_pnl, costs=cost, trades=n_trades,
                         legs=len(pos), **{f"vega:{r}": vega_r[r] for r in roots},
                         **{f"delta_net:{r}": delta_sh[r] + hedge_sh[r] for r in roots}))
        tagrows.append(dict(day=day, **pnl_tag))
        if nav <= 0:
            notes.append(f"{day.date()}: NAV exhausted, run stopped")
            break

        # 4. strategy decides the next targets from today's data only
        ctx = Context(day, today, nav, dict(pos), spots)
        legs = strategy.on_close(ctx)
        if legs is not None:
            target, target_tag = {}, {}
            for lg in legs:
                if abs(lg.qty) < 1e-9:
                    continue
                target[lg.key] = target.get(lg.key, 0.0) + lg.qty
                target_tag[lg.key] = lg.tag

    daily = pd.DataFrame(rows).set_index("day")
    daily["ret"] = daily.nav.pct_change().fillna(daily.nav.iloc[0] / nav0 - 1)
    tags = pd.DataFrame(tagrows).set_index("day").fillna(0.0)
    tr = pd.DataFrame(trades)
    n = int((tr.kind == "trade").sum()) if len(tr) else 0
    s = summarize(daily.ret, pd.Series(0.0, index=daily.index), trades=n)
    s.update(nav_end=float(daily.nav.iloc[-1]), total_costs=float(daily.costs.sum()),
             model_marks=n_model, pnl_options=float(daily.pnl_options.sum()), pnl_hedge=float(daily.pnl_hedge.sum()))
    return RVResult(daily, tr, tags, s, notes)
