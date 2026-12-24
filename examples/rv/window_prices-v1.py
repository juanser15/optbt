"""SPX option prices by hour with the strikes fixed at entry, for every open/close pair of the day. Mid prices, New York time.
straddle: strike nearest the forward. condor: 15/5 delta. dn: straddle delta-hedged each hour. Also the ATM straddle at 14:00 for tenors up to 30 days, held to expiry.
Usage: python window_prices-v1.py HOURLY MARKET OUT"""
import sys
import numpy as np, pandas as pd
from optbt.structures.sources import HourSource
hr, mk, o = sys.argv[1:4]; s = HourSource(hr, "SPXW", mk, open_reserved=True); R, TN = [], []
days = [d for d in s.days() if pd.Timestamp("2023-01-01") <= d <= pd.Timestamp("2026-12-04")]
TEN = {1: (1, 4), 2: (2, 5), 3: (3, 5), 7: (5, 9), 14: (12, 17), 30: (26, 37)}
for d in days:
    ex = {0: d} | {k: e for k, (a, b) in TEN.items() if (e := min((x for x in s.expiries(d) if a <= (x - d).days <= b), key=lambda x: abs((x - d).days - k), default=None)) is not None}
    try: v = s.view(d, list(set(ex.values())))
    except KeyError: continue
    F = v.forward(d); n = len(v.m)
    for i in range(n - 1):
        if not np.isfinite(F[i]): continue
        c = v.chain(d, i); K0 = round(F[i] / 5) * 5.0; L = None
        if c is not None:
            P, C = c[(c.type == "P") & (c.strike < F[i])], c[(c.type == "C") & (c.strike > F[i])]
            pk = lambda x, q: x.strike.iloc[(x.delta.abs() - q).abs().argmin()]
            if len(P) > 1 and len(C) > 1: L = (pk(P, .15), pk(P, .05), pk(C, .15), pk(C, .05))
            if L and not (L[1] < L[0] < L[2] < L[3]): L = None
        def val(j):
            if j == n - 1 and v.end == v.m[j]:
                S = v.settle; st = abs(S - K0); co = np.nan if not L else max(L[0] - S, 0) - max(L[1] - S, 0) + max(S - L[2], 0) - max(S - L[3], 0); return st, co, np.nan
            if not np.isfinite(F[j]): return (np.nan,) * 3
            a = v._px(d, np.array(["C", "P"]), np.array([K0, K0]), j); co = np.nan
            if L: q = v._px(d, np.array(["P", "P", "C", "C"]), np.array(L, float), j)[0]; co = q[0] - q[1] + q[2] - q[3]
            return a[0].sum(), co, a[2].sum()
        V = [val(j) for j in range(i, n)]; w = np.nan if not L else max(L[0] - L[1], L[3] - L[2]); px = np.r_[F[i:n - 1], v.settle] if v.end == v.m[-1] else F[i:n]
        hp = np.cumsum([0.0] + [V[a][2] * (px[a + 1] - px[a]) for a in range(len(V) - 1)])
        for j in range(1, len(V)): R.append(dict(day=d, h1=10 + i, h2=10 + i + j, F=F[i], S1=V[0][0], S2=V[j][0], C1=V[0][1], C2=V[j][1], w=w, hedge=hp[j]))
    j = np.flatnonzero(v.m == 270)
    if len(j) and v.end > 270:
        for k, e in ex.items():
            f = v.forward(e)[j[0]]
            if not np.isfinite(f): continue
            K = round(f / 5) * 5.0; p = v._px(e, np.array(["C", "P"]), np.array([K, K]), j[0])[0].sum()
            try: st = s.settlement(e)
            except Exception: continue
            TN.append(dict(day=d, k=k, dte=(e - d).days, F=f, S=p, pay=abs(st - K), exp=e))
pd.DataFrame(R).to_parquet(f"{o}/win.parquet"); pd.DataFrame(TN).to_parquet(f"{o}/ten.parquet"); print(len(days), len(R), len(TN))
