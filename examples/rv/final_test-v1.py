"""The frozen final test (docs/final-test-2026-12-22.md). Usage: python final_test-v1.py HOURLY MINUTE_FULL MARKET REGIME.csv MGEX.csv OUT.pkl"""
import importlib.util as u
import pickle
import sys

import numpy as np
import pandas as pd

from optbt.intraday.data import MinuteStore
from optbt.structures.engine import run_many, stats
from optbt.structures.sources import HourSource, MinuteSource

m = u.spec_from_file_location("g", "examples/rv/regime_condor_study-v1.py"); g = u.module_from_spec(m); m.loader.exec_module(g)
hr, mn, mk, rf, gf, out = sys.argv[1:7]
rg = pd.read_csv(rf, parse_dates=["date"]).set_index("date").riskOff.astype(bool)
gx = pd.read_csv(gf, parse_dates=["d"]).set_index("d").rk
prev = lambda s, d: s.to_numpy()[s.index.searchsorted(pd.DatetimeIndex(d)) - 1]
A = pd.Timestamp("2026-09-04")
res = {}
for nm, src in (("hora", HourSource(hr, "SPXW", mk, open_reserved=True)), ("minuto", MinuteSource(MinuteStore(mn, mk, open_reserved=True), "SPXW"))):
    r0, r2 = run_many([g.spec("14:00", "larga 5 delta", ten=0), g.spec("14:00", "larga 5 delta", ten=2)], src, A, None)
    days = r0.daily.index
    P, T = {}, {}
    for k, r in (("0", r0), ("2", r2)):
        e = r.trades.set_index("id").entry
        c = r.contrib.assign(e=lambda x: x.id.map(e))
        open_ = c.e.isna()                                               # trades still open at the end: entry = first day they appear
        c.loc[open_, "e"] = c[open_].groupby("id").day.transform("min")
        c["off"], c["q"] = prev(rg, c.e), prev(gx, c.e)
        P[k] = c; T[k] = r.trades.assign(off=prev(rg, r.trades.entry), q=prev(gx, r.trades.entry))
    ok = {"0": lambda c: c.off, "2": lambda c: ~c.off.astype(bool) & (c.q >= 1 / 3)}
    f = lambda c: c.groupby("day").ret.sum().reindex(days, fill_value=0.0)
    S = {"Combinación": f(P["0"][ok["0"](P["0"])]) + f(P["2"][ok["2"](P["2"])]), "0DTE siempre": r0.daily.ret, "2 días siempre": r2.daily.ret}
    N = {"Combinación": P["0"][ok["0"](P["0"])].id.nunique() + P["2"][ok["2"](P["2"])].id.nunique(), "0DTE siempre": P["0"].id.nunique(), "2 días siempre": P["2"].id.nunique()}
    print("==", nm, len(days), days[0].date(), days[-1].date(), "risk-off", int(prev(rg, days).sum()), "GEX bajo", int((prev(gx, days) < 1 / 3).sum()), r0.notes, r2.notes)
    for w in (1, 3):
        for k, s in S.items():
            z = stats(w * s); print(f"{w}% {k:16s} n {N[k]:3d} total {z['total']:.2%} CAGR {z['cagr']:.1%} Sharpe {z['sharpe']:.2f} vol {z['vol']:.1%} DD {z['max_dd']:.1%} peor {w*s.min():.2%}")
    for k in T: print(k, T[k].assign(b=np.where(T[k].off, "off", np.where(T[k].q < 1 / 3, "on, GEX bajo", "on, GEX medio/alto"))).groupby("b").ret.agg(["size", "sum", lambda x: (x > 0).mean()]).round(4).to_dict("index"))
    res[nm] = dict(S=S, N=N, T=T, days=days)
pickle.dump(res, open(out, "wb"))
