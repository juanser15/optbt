"""Leveraged ETF flow and skew inside the final Combo: results by third on the days it already trades, and the book with each one added. Arguments of filter_study-v1.py plus FULL_RUNS last."""
import contextlib, importlib.util as u, io, sys, warnings; warnings.simplefilter("ignore", FutureWarning)
import numpy as np, pandas as pd
m = u.spec_from_file_location("a", "examples/rv/app_value-v1.py"); a = u.module_from_spec(m)
with contextlib.redirect_stdout(io.StringIO()): m.loader.exec_module(a)
D, ST, G, st, al = a.D, a.ST, a.G, a.st, a.al; g, r, h = ST.gex >= 1, ST.hmm == 0, a.F["both"]; one = ST.gex.notna()
q0, q1 = r & g, g; base2, base14 = a.multi(2, q0, 1), a.multi(14, q1, 2); rest = h - base2[0] - base14[0]; n0 = a.R["both"]["trades"] - base2[1] - base14[1]
def book(q2, q14): x2, x14 = a.multi(2, q2, 1), a.multi(14, q14, 2); return rest + x2[0] + x14[0], n0 + x2[1] + x14[1]
def line(q2, q14):
    x, n = book(q2, q14); i = len(x) // 2; s = lambda y: y.mean() / y.std() * 252 ** .5; return dict(trades=n, **{k: v for k, v in st(x).items()}, s1=s(x[:i]), s2=s(x[i:]))
print("corr de percentiles, tercios:", ST[["gex", "letf", "skew", "hmm"]].corr().round(2).to_string())
for c in ("letf", "skew"):
    print(f"\n{c}: resultado medio por trade (% del riesgo) por tercio, dias que el Combo ya opera")
    for k, q in ((2, q0), (14, q1)): y = G[("condor", "14:00", k)].r.reindex(D).where(q); print(k, "dias", y.groupby(ST[c]).agg(["count", "mean", lambda z: (z > 0).mean() * 100]).round(2).to_numpy().tolist())
R = {"Combo": line(q0, q1), "sin GEX": line(r, al), "sin HMM en 2d": line(g, g)}
for c in ("letf", "skew"):
    for z, nm in ((0, "bajo"), (1, "medio"), (2, "alto")): k = ST[c] != z; R[f"+ saltear {c} {nm}"] = line(q0 & k, q1 & k)
    for z, nm in ((0, "bajo"), (2, "alto")): k = ST[c] != z; R[f"{c} {nm} en vez de GEX"] = line(r & k, k); R[f"{c} {nm} en vez de HMM"] = line(g & k, g)
print("\n", pd.DataFrame(R).T.round(2).to_string())
rng = np.random.default_rng(3); s0 = R["Combo"]["sharpe"]; print("\nmejora de Sharpe contra correr la misma senal en el tiempo (500 veces)")
for c in ("letf", "skew"):
    for z in (0, 1, 2):
        d = R[f"+ saltear {c} {('bajo','medio','alto')[z]}"]["sharpe"] - s0; v = ST[c].to_numpy(); w = []
        for q in rng.integers(40, len(D) - 40, 500): k = pd.Series(np.roll(v, q) != z, D); w.append(st(book(q0 & k, q1 & k)[0])["sharpe"] - s0)
        print(c, z, round(d, 2), "mejor que", round(100 * np.mean(np.array(w) < d)), "% del azar")
def wf(cs):
    """each month skip the thirds whose closed Combo trades so far average below zero (60+ sessions of history)"""
    q = {2: q0.copy(), 14: q1.copy()}
    for k in q:
        t = G[("condor", "14:00", k)]; y, ex = t.r.reindex(D), pd.to_datetime(t.exit).reindex(D); b = {2: q0, 14: q1}[k]
        for p, ix in D.to_series().groupby(D.to_period("M")):
            for c in cs:
                for z in (0, 1, 2):
                    p0 = y[b & (ex < ix.iloc[0]) & (ST[c] == z)]
                    if len(p0) >= 30 and p0.mean() < 0: q[k][ix[ST.loc[ix, c] == z]] = False
    return line(q[2], q[14])
print("\nwalk-forward", pd.DataFrame({"Combo": R["Combo"], **{"+".join(c): wf(c) for c in (["letf"], ["skew"], ["letf", "skew"])}}).T.round(2).to_string())
