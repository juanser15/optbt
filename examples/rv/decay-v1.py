"""Time value left through the day by moneyness: 0DTE SPX options picked by delta at 9:35 and followed with the strikes fixed. One-minute quotes at mid. Args: MINUTE_STORE MARKET OUT"""
import sys
import numpy as np, pandas as pd
from optbt.intraday.data import MinuteStore
from optbt.structures.sources import MinuteSource
mn, mk, o = sys.argv[1:4]; S = MinuteSource(MinuteStore(mn, mk, open_reserved=True), "SPXW"); R = []
for d in S.days():
    if d < pd.Timestamp("2025-12-01") or d > pd.Timestamp("2026-12-04"): continue
    try: v = S.view(d, [d])
    except KeyError: continue
    m = np.asarray(v.m)
    if m[-1] < 385: continue
    j = int(np.flatnonzero(m == 5)[0]); c = v.chain(d, j); F = v.forward(d)
    if c is None or not np.isfinite(F[j]): continue
    L, lab = [], []
    for q in (.5, .4, .25, .10, .05):
        for t in "PC":
            x = c[c.type == t]; i = (x.delta.abs() - q).abs().idxmin()
            if abs(abs(x.delta[i]) - q) < .35 * q: L.append((d, t, float(x.strike[i]))); lab.append((q, t))
    P = np.asarray(v.path(L)); P = P[0] if P.ndim == 3 else P; P = pd.DataFrame(P, columns=m).ffill(axis=1).to_numpy()
    f = pd.Series(F).ffill().to_numpy()
    for (q, t), (_, _, K), p in zip(lab, L, P):
        tv = np.maximum(p - np.maximum((f - K) if t == "C" else (K - f), 0), 0); tv = np.where(m >= 390, 0, tv); g = np.arange(5, 391, 5); k = np.searchsorted(m, np.minimum(g, m[-1])); R.append(pd.DataFrame(dict(day=d, q=q, t=t, m=g, tv=tv[k], p=p[k])))
R = pd.concat(R); R.to_parquet(f"{o}/decay.parquet"); Z = R.dropna().groupby(["q", "m"]).tv.mean().unstack("q"); N = 100 * Z / Z.loc[5]; print("dias", R.day.nunique(), "valor inicial", Z.loc[5].round(2).to_dict())
print(N.loc[[5, 30, 60, 90, 120, 150, 180, 210, 240, 270, 300, 330, 360, 375, 385]].round(0).to_string()); g = np.array([5, 30, 90, 150, 210, 270, 330, 360, 375]); print("raiz del tiempo", dict(zip(g, (100 * np.sqrt((390 - g) / 385)).round(0))))
h = Z.diff(-12); print("perdida por tramo % del valor inicial"); print(pd.DataFrame({f"{a}-{b}": N.loc[a] - N.loc[b] for a, b in ((5, 60), (60, 120), (120, 180), (180, 240), (240, 300), (300, 360), (360, 385))}).round(0).to_string())
# the typical day: median price left with fixed strikes; and the at-the-money option of each moment (what a chart by moneyness shows)
Q = R.dropna().groupby(["day", "q", "m"]).p.sum().unstack("m"); Q = 100 * Q.div(Q[5], axis=0); print("dia tipico: mediana del precio que queda, strikes fijos"); print(Q.groupby("q").median().T.loc[[5, 30, 60, 90, 120, 150, 180, 210, 240, 270, 300, 330, 360, 375, 385]].round(0).to_string()); print("promedio"); print(Q.groupby("q").mean().T.loc[[5, 60, 120, 180, 270, 330, 385]].round(0).to_string())
A = {}
for d in R.day.unique():
    v = S.view(pd.Timestamp(d), [pd.Timestamp(d)]); m = np.asarray(v.m); f = v.forward(pd.Timestamp(d)); x = {}
    for g in range(5, 390, 10):
        j = int(np.searchsorted(m, g)); c = v.chain(pd.Timestamp(d), j) if j < len(m) and np.isfinite(f[j]) else None
        if c is None: continue
        for n, a, b in (("ATM", .4, .6), ("OTM", 0, .4)):
            y = c[(c.type.eq("C") & (c.strike >= f[j]) | c.type.eq("P") & (c.strike <= f[j]) | (n == "ATM")) & c.delta.abs().between(a, b)]; tv = y.mid - np.where(y.type == "C", np.maximum(f[j] - y.strike, 0), np.maximum(y.strike - f[j], 0)); x[(n, g)] = tv.mean()
    A[d] = x
A = pd.DataFrame(A).T.mean(); A.index = pd.MultiIndex.from_tuples(A.index); A = A.unstack(0); A = 100 * A / A.iloc[0]; print("opcion de cada momento por delta (como el grafico de BofA)"); print(A.iloc[::3].round(0).T.to_string()); A.to_pickle(f"{o}/decay_bucket.pkl")
