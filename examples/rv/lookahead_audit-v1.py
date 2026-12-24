"""Look-ahead checks: signals one more day old, thresholds and direction learned only from the past, the regime rebuilt with past data only, and what was known before the big days.
Args: filter_study-v1.py arguments plus REGIME.csv last."""
import importlib.util as u, sys
import numpy as np, pandas as pd
from numba import njit
rf = sys.argv.pop(); m = u.spec_from_file_location("f", "examples/rv/filter_study-v1.py"); f = u.module_from_spec(m); m.loader.exec_module(f)
pd.set_option("display.width", 220); D, ST, G, o = f.D, f.ST, f.G, f.o; H = ("11:00", "12:00", "13:00")
iv = pd.concat([G[("condor", h, 0)].r.reindex(D) for h in H], axis=1).mean(axis=1); s14 = pd.concat([G[("condor", h, 0)].r.reindex(D) for h in ("14:00", "15:00")], axis=1).mean(axis=1)
d2, d14 = G[("condor", "14:00", 2)].r.reindex(D), G[("condor", "14:00", 14)].r.reindex(D); sh = lambda x: x.fillna(0).mean() / x.fillna(0).std() * 252 ** .5
def legs(S): return dict(ivrv=(iv, S.rich == 0), risk_off=(s14, S.hmm == 1), dos=(d2, (S.hmm == 0) & (S.gex >= 1)), catorce=(d14, S.gex >= 1))
print("1. señal con dias extra de atraso: media por operacion y Sharpe por fecha de entrada")
for k in (0, 1, 2, 5): L = legs(ST.shift(k)); print(k, {n: (round(y[q].mean(), 2), round(sh(y.where(q)), 2)) for n, (y, q) in L.items()})
print("   señal del MISMO dia (trampa, solo para comparar)", {n: (round(y[q].mean(), 2), round(sh(y.where(q)), 2)) for n, (y, q) in legs(ST.shift(-1)).items()})
print("2. direccion y tercio elegidos solo con el pasado (mensual, desde 2024)"); mon = pd.PeriodIndex(D, freq="M"); O = D >= "2024-01-01"
def wf(y, s, n0=60):
    t = pd.Series(False, D)
    for p in mon[O].unique():
        a = D < p.start_time - pd.Timedelta(days=0); b = mon == p; g = [(y[a & (s == z)].mean() * (c := (y[a & (s == z)]).count()) / (c + n0)) for z in sorted(s.dropna().unique())]; t |= pd.Series(b, D) & s.isin([z for z, v in zip(sorted(s.dropna().unique()), g) if v > 0 and v == max(g)])
    return t
for n, y, s in (("ivrv 0DTE 11-13", iv, ST.rich), ("hmm 0DTE 14-15", s14, ST.hmm), ("hmm 2 dias", d2, ST.hmm), ("gex 14 dias", d14, ST.gex)):
    q = wf(y, s); print(n, "WF n", int((q & O).sum()), "media", round(y[q & O].mean(), 2), "sharpe", round(sh(y.where(q)[O]), 2), "| siempre", round(y[O].mean(), 2), round(sh(y[O]), 2))
@njit(cache=True)
def em(x, mu, sd, A, pi, it):
    n = len(x); a = np.zeros((n, 2)); b = np.zeros((n, 2)); c = np.zeros(n); B = np.zeros((n, 2)); old = -1e300
    for _ in range(it):
        for t in range(n):
            for k in range(2): B[t, k] = np.exp(-.5 * ((x[t] - mu[k]) / sd[k]) ** 2) / sd[k] + 1e-300
        for t in range(n):
            for k in range(2): a[t, k] = B[t, k] * (pi[k] if t == 0 else a[t-1, 0] * A[0, k] + a[t-1, 1] * A[1, k])
            c[t] = a[t].sum(); a[t] /= c[t]
        b[n-1] = 1
        for t in range(n - 2, -1, -1):
            for k in range(2): b[t, k] = (A[k, 0] * B[t+1, 0] * b[t+1, 0] + A[k, 1] * B[t+1, 1] * b[t+1, 1]) / c[t+1]
        g = a * b; X = np.zeros((2, 2))
        for t in range(n - 1):
            for i in range(2):
                for j in range(2): X[i, j] += a[t, i] * A[i, j] * B[t+1, j] * b[t+1, j] / c[t+1]
        for k in range(2):
            w = g[:, k].sum(); mu[k] = (g[:, k] * x).sum() / w; sd[k] = max(np.sqrt((g[:, k] * (x - mu[k]) ** 2).sum() / w), .2); A[k] = X[k] / X[k].sum()
        pi[:] = g[0]; ll = np.log(c).sum()
        if ll - old < 1e-6: break
        old = ll
    lb = np.log(B); la = np.log(A + 1e-300); d = np.log(pi + 1e-300) + lb[0]
    for t in range(1, n): d = np.array([max(d[0] + la[0, k], d[1] + la[1, k]) + lb[t, k] for k in range(2)])
    lo = 0 if mu[0] < mu[1] else 1; return a[n-1, lo], d[lo] > d[1-lo]
R = pd.read_csv(rf, parse_dates=["date"]).set_index("date"); x = R.spread.to_numpy(); ro = R.riskOff.astype(str).str.lower().eq("true"); i0 = R.index.searchsorted(pd.Timestamp("2022-12-30")); Z = {}
for n in (504,):
    for i in range(i0, len(x)):
        w = x[i - n + 1:i + 1].copy(); q = np.percentile(w, [20, 70]); Z[R.index[i]] = em(w, q.copy(), np.array([w.std(), w.std()]), np.array([[.95, .05], [.05, .95]]), np.array([.5, .5]), 300)
Z = pd.DataFrame(Z, index=["p", "v"]).T; me = Z.v.astype(bool); print("3. regimen rehecho con ventana de 2 años y solo datos pasados: coincide con el archivo", round((me == ro.reindex(me.index)).mean() * 100, 1), "%; corr de probabilidad", round(np.corrcoef(Z.p.astype(float), R.probability.reindex(Z.index))[0, 1], 3), "risk-off", me.mean().round(2), ro.reindex(me.index).mean().round(2))
h = me.astype(float); h = h.iloc[h.index.searchsorted(D) - 1].set_axis(D); S2 = ST.assign(hmm=h); print("   patas con MI regimen", {n: (round(y[q].mean(), 2), round(sh(y.where(q)), 2)) for n, (y, q) in legs(S2).items() if n in ("risk_off", "dos")})
c = f.op.spx_close; r = (100 * np.log(c / c.shift())).reindex(D); big = r.abs() > 2; print("4. dias >2%:", int(big.sum()), "base", round(big.mean() * 100, 1), "%; por estado de AYER"); print({s: {int(z): (int(big[ST[s] == z].sum()), round(100 * big[ST[s] == z].mean(), 1)) for z in sorted(ST[s].dropna().unique())} for s in ("gex", "hmm", "rich", "skew", "slope", "level")})
W = pd.read_parquet(o / "win.parquet"); W = W[W.S1 > 1]; W["b"] = 100 * (W.S2 / W.S1 - 1); print("5. COMPRAR straddle 0DTE hasta el cierre, % de la prima, por mañana (movimiento desde apertura / VIX diario, percentil) y estados")
for hh in (11, 12, 13, 14):
    b = W[(W.h1 == hh) & (W.h2 == 16)].set_index("day").b.reindex(D); mv = f.th(f.M[hh].reindex(D)); q = {"mañana chica": mv == 0, "media": mv == 1, "grande": mv == 2, "grande y IVRV alto": (mv == 2) & (ST.rich == 2), "grande y GEX bajo": (mv == 2) & (ST.gex == 0), "grande, IVRV>=1": (mv == 2) & (ST.rich >= 1), "IVRV alto": ST.rich == 2}
    print(hh, {k: (int(b[v].count()), round(b[v].mean(), 1), round(b[v].mean() / b[v].std() * b[v].count() ** .5, 1)) for k, v in q.items()}); 
    g = b[(mv == 2) & (ST.rich >= 1)]; print("    por año grande, IVRV>=1", g.groupby(g.index.year).mean().round(0).to_dict(), "sin 5 mejores", round(g.sort_values()[:-5].mean(), 1), "| en dias >2%", round(b[big].mean(), 0))
