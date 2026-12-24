"""A funded base (a risk asset and a safe asset, weights switched by a signal) with saved options runs on top as overlays.

Assets: MARKET/assets/<TICKER>.csv with date,open,close,adj (adj = close adjusted for dividends). The base trades at the open after the signal's close, on every switch and
at each month start. An overlay adds `mult` times the daily account return of its run; the portfolio is its margin. Sharpe subtracts BIL when that file is there."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from optbt.structures.engine import sortino, stats
from optbt.structures.spec import StructureError, StructureSpec

COMBO = dict(source="hour:SPXW", start="2023-01-01", signals=("file:regime", "file:mgex-v1-percentil"),
             runs=(("combo 0dte risk-off", 0, 0, 0, 1.0, [("file:regime", ">", .5)]), ("combo 2-day risk-on", 2, 2, 5, .5, [("file:regime", "<", .5), ("file:mgex-v1-percentil", ">", 33.34)])),
             hedge=18.0,      # notional of each strangle, % of the account: about 2% a year in premium
             ivrv="file:implicita-vs-realizada-percentil",      # 7-day implied over 10-day realized, percentile of a year
             extra=("combo 14-day gex", 14, 12, 17, .2, [("file:mgex-v1-percentil", ">", 33.34)]))      # optional third leg, 0.2% a trade, about ten open at once


def combo_specs(extra=False, ivrv=False, split=False, hedge=False, cap=False):
    """the runs of Combo Signals Condor at 1% a day: 15 delta sold, 5 bought, 14:00, held to expiry. extra adds the 14-day leg; ivrv adds 0DTE condors at 11:00, 12:00 and 13:00
    (a third of 1% each) when implied over realized is in its low third; split sells the risk-off 0DTE condor half at 14:00 and half at 15:00;
    hedge buys 0DTE 10-delta strangles at 10:00 and 11:00 (18% of the account in notional each) when implied over realized is in its high third; cap: 1.5% instead of 2% at risk
    on the days when both 0DTE rules sell"""
    low, off = (COMBO["ivrv"], "<", 33.33), (COMBO["signals"][0], ">", .5)
    a, b = COMBO["runs"]
    A = [(a[0], a, "14:00")] if not split else [(f"{a[0]} {h}h", a[:4] + (.5,) + a[5:], f"{h}:00") for h in (14, 15)]
    A += [(b[0], b, "14:00")] + ([(COMBO["extra"][0], COMBO["extra"], "14:00")] if extra else [])
    A += [(f"combo 0dte iv-rv {h}h", ("", 0, 0, 0, 1 / 3, [low]), f"{h}:00") for h in (11, 12, 13)] if ivrv else []
    legs = [dict(type=t, qty=q, by="delta", value=v) for t in "PC" for q, v in ((-1, .15), (1, .05))]
    fl = lambda F: [dict(var=v, op=o, value=x) for v, o, x in F]
    def size(z, F): return dict(kind="max_loss", value=z, **(dict(when=dict(mult=.75, filters=fl([off if F == [low] else low]))) if cap and ivrv and F in ([low], [off]) else {}))
    R = [(n + (" cap" if "when" in size(z, f) else ""), dict(legs=legs, dte=dict(target=t, min=a, max=b), entry=dict(time=h, max_open=60), size=size(z, f), filters=fl(f))) for n, (_, t, a, b, z, f), h in A]
    if hedge:
        R += [(f"combo hedge strangle {h}h", dict(legs=[dict(type=t, qty=1, by="delta", value=.10) for t in "PC"], dte=dict(target=0, min=0, max=0), entry=dict(time=f"{h}:00", max_open=60),
                                                  size=dict(kind="notional", value=COMBO["hedge"]), filters=fl([(COMBO["ivrv"], ">", 66.66)]))) for h in (10, 11)]
    return R


def plan(market, asof=None, account=1e6, size=1.0, opts=(True,) * 5) -> dict:
    """the orders of Combo Signals Condor for the session after the close `asof` (default: the last close that every signal has)"""
    V = dict(hmm=COMBO["signals"][0], gex=COMBO["signals"][1], ivrv=COMBO["ivrv"]); S = {k: market.series(v) for k, v in V.items()}
    d = min(s.index[-1] for s in S.values()) if not asof else pd.Timestamp(asof)
    nxt = d + pd.offsets.BDay(1); X = {k: market.value(v, nxt) for k, v in V.items()}
    if any(x != x for x in X.values()):
        raise StructureError("asof", f"no value at {d.date()} for: " + ", ".join(k for k, x in X.items() if x != x))
    old = [k for k, s in S.items() if s.index[s.index.searchsorted(nxt) - 1] < d]
    third = lambda x: "low" if x < 33.33 else "high" if x > 66.66 else "mid"
    R = dict(hmm=dict(value=X["hmm"], state="risk-off" if X["hmm"] > .5 else "risk-on"), gex=dict(value=X["gex"], state="low" if not X["gex"] > 33.34 else third(X["gex"])), ivrv=dict(value=X["ivrv"], state=third(X["ivrv"])))
    spx = market.x.SPX.loc[:d].iloc[-1] if market.x is not None and len(market.x.SPX.loc[:d]) else None
    O = []
    for n, q in combo_specs(*opts):
        sp = StructureSpec.from_dict(dict(q, root="SPXW"))
        if market.passes(sp.filters, nxt) is not None:
            continue
        m, h, z = sp.when_mult if sp.when and market.passes(sp.when, nxt) is None else 1.0, sp.entry_m + 570, sp.size
        o = dict(time=f"{h // 60}:{h % 60:02d}", side="Buy" if sp.size_kind == "notional" else "Sell", dte=sp.dte, name=n, why="hedge" if sp.size_kind == "notional" else "14-day" if sp.dte == 14 else "2-day" if sp.dte == 2 else "ivrv" if "iv-rv" in n else "risk-off")
        o.update(dict(notional=account * size * z / 100, contracts=account * size * z / 100 / (100 * spx) if spx else None) if o["side"] == "Buy" else dict(risk_pct=z * m * size, risk=account * size * z * m / 100)); O.append(o)
    return dict(asof=str(d.date()), session=str(nxt.date()), spx=spx, account=account, size=size, readings=R, old=old, orders=sorted(O, key=lambda o: (int(o["time"].split(":")[0]), o["dte"])))


class Assets:
    def __init__(self, market):
        self.dir, self._c = Path(market) / "assets", {}

    def names(self):
        return sorted(p.stem for p in self.dir.glob("*.csv")) if self.dir.exists() else []

    def get(self, t) -> pd.DataFrame:
        """dividend-adjusted open (o) and close (a) by session"""
        if t not in self._c:
            if t not in self.names():
                raise StructureError("base", f"no price file {t}.csv in the assets folder")
            x = pd.read_csv(self.dir / f"{t}.csv", parse_dates=["date"]).set_index("date").sort_index()
            if x.index.duplicated().any() or not (x[["open", "close", "adj"]] > 0).all().all():
                raise StructureError("base", f"{t}.csv has repeated dates or prices that are not positive")
            self._c[t] = pd.DataFrame(dict(o=x.open * x.adj / x.close, a=x.adj))
        return self._c[t]

    def ret(self, t, days) -> pd.Series:
        a = self.get(t).a
        return (a / a.shift()).reindex(days).fillna(1.0) - 1


def base_returns(assets: Assets, market, days, b: dict) -> tuple[pd.Series, pd.Series]:
    """-> daily returns, stressed state by session"""
    w1, w0, cost = float(b.get("on", .25)), float(b.get("off", 0)), float(b.get("cost_bp", 1)) / 1e4
    if not (0 <= w1 <= 2 and 0 <= w0 <= 2):
        raise StructureError("base", "weights go from 0% to 200%")
    sig = b.get("signal") or ""
    if sig:
        v = [market.value(sig, d, b.get("n") or 0) for d in days]
        off = pd.Series([(x > float(b["value"])) if b.get("op", ">") == ">" else (x < float(b["value"])) for x in v], days)
        if np.isnan(v).any():
            raise StructureError("base", f"the signal has no value for {int(np.isnan(v).sum())} of the {len(days)} sessions, first {days[int(np.argmax(np.isnan(v)))].date()}")
    else:
        off = pd.Series(False, days)
    S, X = assets.get(b.get("risk", "SPY")), assets.get(b.get("safe", "IEF"))
    miss = [d for d in days if d not in S.index or d not in X.index]
    if miss:
        raise StructureError("base", f"no asset prices for {len(miss)} sessions, first {miss[0].date()}")
    us = ux = 0.0; last = None; nav = []
    for d in days:
        w, so, xo = (w0 if off[d] else w1), S.o[d], X.o[d]
        v = us * so + ux * xo if last else 1.0
        if not last or last != (w, d.month):
            t, k = w * v / so, (1 - w) * v / xo
            if last:
                v -= (abs(t - us) * so + abs(k - ux) * xo) * cost
            us, ux, last = w * v / so, (1 - w) * v / xo, (w, d.month)
        nav.append(us * S.a[d] + ux * X.a[d])
    s = pd.Series(nav, days)
    return s / s.shift(fill_value=1.0) - 1, off


def metrics(r, cash=None):
    x = r - cash if cash is not None else r
    return dict(stats(r), sharpe=float(x.mean() / x.std() * 252 ** .5) if x.std() > 0 else None, sortino=sortino(x), worst=float(r.min()))


def combine(assets: Assets, market, overlays, b: dict, bench=(), start=None, end=None, grid_w=(0, .25, .5, .75, 1), grid_k=(0, 1, 2, 3, 4, 5)) -> dict:
    """overlays: [(name, daily returns, multiplier, trades)]"""
    if overlays:
        a, z = max(r.index[0] for _, r, _, _ in overlays), min(r.index[-1] for _, r, _, _ in overlays)
        days = overlays[0][1].index
        for _, r, _, _ in overlays[1:]:
            days = days.union(r.index)
        days = days[(days >= a) & (days <= z)]
    else:
        days = assets.get(b.get("risk", "SPY")).index
    days = pd.DatetimeIndex([d for d in days if (not start or d >= pd.Timestamp(start)) and (not end or d <= pd.Timestamp(end))])
    if len(days) < 20:
        raise StructureError("period", "the runs share fewer than 20 sessions")
    cash = assets.ret("BIL", days) if "BIL" in assets.names() else None
    B, off = base_returns(assets, market, days, b)
    O = sum((r.reindex(days).fillna(0.0) * k for _, r, k, _ in overlays), pd.Series(0.0, days))
    n = sum(int(((t.entry >= days[0]) & (t.entry <= days[-1])).sum()) for _, _, _, t in overlays)
    L = [("Portfolio", B + O, True, n)] + ([("Base only", B, True, None), ("Overlays only", O, False, n)] if overlays else []) + [(t, assets.ret(t, days), True, None) for t in bench]
    top = max([abs(k) for _, _, k, _ in overlays] or [1]) or 1
    G = []
    if overlays:
        for w in grid_w:
            bb = base_returns(assets, market, days, dict(b, on=w))[0]
            for k in grid_k:
                m = metrics(bb + O * (k / top), cash)
                G.append(dict(w=w, k=k, **{q: m[q] for q in ("cagr", "sharpe", "sortino", "vol", "max_dd")}))
    rows = []
    for nm, r, fund, t in L:
        e = (1 + r).cumprod()
        rows.append(dict(name=nm, trades=t, eq=(e - 1).round(6).tolist(), dd=(e / e.cummax().clip(lower=1) - 1).round(6).tolist(), years={int(y): float((1 + g).prod() - 1) for y, g in r.groupby(r.index.year)},
                         **metrics(r, cash if fund else None)))
    c = float(O.corr(assets.ret(b.get("risk", "SPY"), days))) if overlays and O.std() > 0 else None
    return dict(dates=[str(d.date()) for d in days], rows=rows, grid=G, corr=c, off_share=float(off.mean()), cash=cash is not None)
