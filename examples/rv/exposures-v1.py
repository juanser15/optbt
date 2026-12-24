"""Is it one risk or several? Exposures, alpha over the unfiltered premium, eigenvalues and shock days of the Combo legs. Same arguments as filter_study-v1.py plus APP_RUNS last."""
import importlib.util as u, pickle, sys
import numpy as np, pandas as pd
ap = sys.argv.pop(); m = u.spec_from_file_location("f", "examples/rv/filter_study-v1.py"); f = u.module_from_spec(m); m.loader.exec_module(f)
pd.set_option("display.width", 220); D, ST, G, o = f.D, f.ST, f.G, f.o; K = pd.read_parquet(o / "contrib.parquet"); K = K[K.s == "condor"]
run = lambda n: 100 * pd.read_parquet(f"{ap}/{n}-v1/daily.parquet").ret.reindex(D).fillna(0)
hr = lambda H, q: sum(G[("condor", f"{h}:00", 0)].r.reindex(D).where(q, 0).fillna(0) for h in H) / len(H) / 100; al = pd.Series(True, D)
un = lambda t, k: 100 * K[(K.t == t) & (K.k == k)].groupby("day").ret.sum().reindex(D).fillna(0)
F = pd.DataFrame({"0DTE risk-off": run("combo-0dte-risk-off"), "2 dias": run("combo-2-day-risk-on"), "14 dias": run("combo-14-day-gex"), "IV/RV bajo": hr((11, 12, 13), ST.rich == 0)}); F2 = F.assign(**{"0DTE risk-off": hr((14, 15), ST.hmm == 1)})
N = pd.DataFrame({"0DTE risk-off": un("14:00", 0), "2 dias": un("14:00", 2), "14 dias": un("14:00", 14) * 2, "IV/RV bajo": hr((11, 12, 13), al)})     # same structures and size, no signal
print("control pata 0DTE", np.abs(F["0DTE risk-off"] - hr((14,), ST.hmm == 1)).max(), "2d", np.abs(F["2 dias"] - 100 * 0).mean())
c = f.op.spx_close; r = 100 * np.log(c / c.shift()).reindex(D); X = pd.DataFrame({"SPX": r, "SPX2": r ** 2 - (r ** 2).mean(), "dVIX": f.op.vix_close.diff().reindex(D)}); X["dVIX"] -= X.SPX * np.polyfit(X.SPX, X.dVIX, 1)[0]
def ols(y, X, lag=5):
    A = np.column_stack([np.ones(len(X)), X]); iv = np.linalg.inv(A.T @ A); b = iv @ A.T @ y; e = y - A @ b; g = A * e[:, None]; S = g.T @ g
    for l in range(1, lag + 1): w = 1 - l / (lag + 1); q = g[l:].T @ g[:-l]; S += w * (q + q.T)
    se = np.sqrt(np.diag(iv @ S @ iv)); return b, b / se, 1 - e.var() / y.var(), e
def reg(Y, X, nm):
    T = {}
    for n in Y: b, t, R2, e = ols(Y[n].to_numpy(float), X.to_numpy(float) if not isinstance(X, dict) else X[n].to_numpy(float)); T[n] = {"alfa %/año": b[0] * 252, "t": t[0], "R2": R2 * 100, "sharpe alfa": b[0] / e.std() * 252 ** .5} | {f"b{i}": v for i, v in enumerate(b[1:], 1)} | {f"t{i}": v for i, v in enumerate(t[1:], 1)}
    print("\n" + nm); print(pd.DataFrame(T).T.round(2).to_string()); return T
Q = {"Combo hoy": F.iloc[:, :2].sum(axis=1), "+14 dias": F.iloc[:, :3].sum(axis=1), "+IV/RV": F.sum(axis=1), "+IV/RV y 0DTE 14+15": F2.sum(axis=1)}; U = N.sum(axis=1)
s = lambda x: dict(cagr=((1 + x / 100).prod() ** (252 / len(x)) - 1) * 100, sharpe=x.mean() / x.std() * 252 ** .5, vol=x.std() * 252 ** .5, dd=100 * ((e := (1 + x / 100).cumprod()) / e.cummax().clip(lower=1) - 1).min(), worst=x.min()); print(pd.DataFrame({k: s(v) for k, v in (Q | {"sin señales": U} | {n: F[n] for n in F} | {"0DTE 14+15": F2.iloc[:, 0]} | {"NF " + n: N[n] for n in N}).items()}).T.round(2).to_string())
o1 = reg(F.assign(**Q), X, "1. contra el mercado: SPX, SPX^2 (movimiento), VIX aparte del SPX"); o1b = reg(pd.DataFrame({"sin señales": U}), X, "  la misma cartera sin señales"); print("SPX corr", {k: round(v.corr(r), 2) for k, v in Q.items()})
o2 = reg(F, {n: N[[n]] for n in N}, "2a. cada pata contra la misma pata sin señal (alfa = aporte de la señal)"); o3 = reg(pd.DataFrame(Q), N, "2b. cartera contra las cuatro estructuras sin señal")
rng = np.random.default_rng(1)
def pca(Z, nm):
    C = Z.corr(); w, V = np.linalg.eigh(C); w = w[::-1]; V = V[:, ::-1]; nb = lambda w: w.sum() ** 2 / (w ** 2).sum(); print("\n3.", nm); print(C.round(2).to_string()); print("autovalores %", (100 * w / w.sum()).round(0), "apuestas efectivas", round(nb(w), 2), "de", len(w), "PC1", dict(zip(Z, (V[:, 0] * np.sign(V[:, 0].sum())).round(2))))
    sd = Z.std(); rc = sd * 0 + (Z.cov() @ np.ones(len(sd))) ; print("aporte al riesgo %", (100 * rc / rc.sum()).round(0).to_dict(), "ratio de diversificacion", round(sd.sum() / Z.sum(axis=1).std(), 2)); return w
W1 = pca(N, "sin señales"); W2 = pca(F, "con señales"); W3 = pca(F2, "con señales, 0DTE en 14+15"); a = r.abs(); big = a >= a.quantile(.9); pca(N[big], "sin señales, 10% de dias mas movidos"); W4 = pca(F[big], "con señales, 10% de dias mas movidos")
ac = F != 0; print("\npatas activas por dia", ac.sum(axis=1).value_counts(normalize=True).sort_index().mul(100).round(0).to_dict()); print("corr solo dias con ambas activas"); print(pd.DataFrame({x: {y: F[x][ac[x] & ac[y]].corr(F[y][ac[x] & ac[y]]) if x != y else 1 for y in F} for x in F}).round(2).to_string())
print("\n4. SHOCKS. movimiento del SPX por dia"); b = pd.cut(a, [-1, .5, 1, 1.5, 2, 20], labels=["<0.5", "0.5-1", "1-1.5", "1.5-2", ">2"]); print(F.assign(combo=F.sum(axis=1), sin=U, n=1).groupby(b).agg({**{x: "mean" for x in F}, "combo": "mean", "sin": "mean", "n": "size"}).round(3).to_string())
P = pd.read_parquet(o / "path.parquet"); P.columns = [int(x) for x in P.columns]; h = np.log(P).diff(axis=1).iloc[:, 1:]; z = h.abs() / h.abs().rolling(60, min_periods=20).median().shift(); sh = z.max(axis=1) > 4; print("dias con shock intradiario", int(sh.sum()))
for nm, q in (("shock", sh), ("sin shock", ~sh)): L = F[q] < -.15; k = L.sum(axis=1); print(nm, "patas que pierden >0.15%:", k.value_counts(normalize=True).sort_index().mul(100).round(0).to_dict(), "| media con señales", round(F.sum(axis=1)[q].mean(), 3), "sin", round(U[q].mean(), 3))
L = F < -.15; one = L.any(axis=1); rest = [(F.loc[d].drop(F.columns[L.loc[d]]).sum(), F.loc[d][L.loc[d]].sum(), int(L.loc[d].sum())) for d in D[one]]; q = pd.DataFrame(rest, columns=["otras", "caidas", "n"]); print("dias en que cae alguna pata", len(q), "cae una sola %", round((q.n == 1).mean() * 100), "las otras compensan % de la perdida (media)", round(-q.otras.sum() / q.caidas.sum() * 100), "dias en que las otras suman >0 %", round((q.otras > 0).mean() * 100))
t = F.sum(axis=1).nsmallest(8).index; print(F.loc[t].assign(total=F.sum(axis=1)[t], SPX=r[t]).round(2).to_string())
pickle.dump(dict(F=F, F2=F2, N=N, Q=Q, U=U, r=r, W=(W1, W2, W3, W4), o1=o1, o2=o2, o3=o3, sh=sh), open(o / "expo.pkl", "wb"))
