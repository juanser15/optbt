"""Grid results: GEX cut-off x lookback, deltas, tenors, hours, exits; each with and without the GEX filter; and the Combo with a 14-day leg. Usage: python grid_study-v1.py MGEX.xlsx COND.parquet RUNS_DIR"""
import pickle, sys
import numpy as np, pandas as pd
from optbt.structures.engine import stats
xl, cf, o = sys.argv[1:4]; D = pd.DatetimeIndex(pd.read_parquet(f"{o}/days.parquet").day)
w = pd.read_excel(xl, sheet_name="MGEX v1 diario", header=None); h = next(i for i in range(12) if any("252" in str(x) for x in w.iloc[i])); w.columns = [str(x) for x in w.iloc[h]]; w = w.iloc[h + 1:]; print(list(w.columns)); print(w.head(2).to_string())
C = pd.read_parquet(cf).ffill(limit=3); prev = lambda s: pd.Series(s.to_numpy()[s.index.searchsorted(D) - 1], D); gx, off, il, pe = (prev(C[c].dropna()) for c in ("gex", "hmm", "illiq", "pens")); off = off == 1; il = il >= 2 / 3
T = pd.concat([pd.read_parquet(f"{o}/gt{p}.parquet") for p in (0, 1)]); K = pd.concat([pd.read_parquet(f"{o}/gc{p}.parquet") for p in (0, 1)]); a = pd.read_parquet(f"{o}/trades.parquet"); b = pd.read_parquet(f"{o}/contrib.parquet"); a, b = a[a.s == "condor"], b[b.s == "condor"]
BT = {("base", k, t): x for (k, t), x in a.groupby(["k", "t"])} | {q: x for q, x in T.groupby(["g", "k", "a", "b"])}; BC = {("base", k, t): x for (k, t), x in b.groupby(["k", "t"])} | {q: x for q, x in K.groupby(["g", "k", "a", "b"])}


def run(j, mask=None):
    t, c = BT[j], BC[j]; e = c.id.map(t.set_index("id").entry); q = e.notna(); c, e = c[q], e[q]
    if mask is not None: q = mask.reindex(e).to_numpy(bool); c = c[q]
    r = c.groupby("day").ret.sum().reindex(D, fill_value=0.0); s = stats(r); t = t if mask is None else t[mask.reindex(t.entry).to_numpy(bool)]
    return r, dict(n=c.id.nunique(), cagr=s["cagr"], sharpe=s["sharpe"], vol=s["vol"], dd=s["max_dd"], per=float((100 * t.points / t.max_loss).mean()))


out = {}; col = [c for c in w.columns if "MGEX" in c or "GEX v1" in c]; print("columnas gex", col)
raw = pd.Series(pd.to_numeric(w[sys.argv[4]] if len(sys.argv) > 4 else w[col[0]], errors="coerce").to_numpy(), pd.to_datetime(w.iloc[:, 0].astype(str))).dropna().sort_index()
rk = lambda n: raw.rolling(n + 1).apply(lambda x: (x[:-1] < x[-1]).mean(), raw=True)
chk = prev(rk(252).dropna()); print("mi percentil contra el del estudio: dif max", (chk - gx).abs().max(), "corr", chk.corr(gx, method="spearman"))
R = []
for n in (63, 126, 252, 504, 756):
    p = prev(rk(n).dropna())
    for z in (0, .1, .2, 1 / 3, .4, .5, 2 / 3):
        for k in (1, 2, 3, 7, 14): R.append(dict(win=n, z=round(z, 2), k=k, **run(("base", k, "14:00"), p >= z - 1e-9)[1]))
A = pd.DataFrame(R); out["cut"] = A; m = A.pivot_table(index="win", columns="z", values="sharpe"); print("Sharpe medio de 5 plazos por ventana y corte"); print(m.round(2).to_string()); print(A[A.win == 252].pivot(index="k", columns="z", values="sharpe").round(2).to_string())
nb = gx >= 1 / 3 - 1e-6; R = []
for j in BT:
    if j[0] == "base" and j[2] != "14:00" and j[1] != 0: continue
    for nm, q in (("always", None), ("gex", nb), ("combo", off if j[1] == 0 else ~off & nb), ("hmm on", ~off), ("gex+illiq", nb & ~il)): R.append(dict(j=j, f=nm, **run(j, q)[1]))
Q = pd.DataFrame(R); out["grid"] = Q; print(Q.pivot(index="j", columns="f", values="sharpe").round(2).to_string()); print(Q[Q.f == "gex"].set_index("j")[["n", "cagr", "vol", "dd", "per"]].round(4).to_string())
g, r0 = run(("base", 0, "14:00"), off); t, r2 = run(("base", 2, "14:00"), ~off & nb); x, r14 = run(("base", 14, "14:00"), nb); P = {}
line = lambda r, n: dict(n=n, cagr=stats(r)["cagr"], sharpe=stats(r)["sharpe"], vol=stats(r)["vol"], dd=stats(r)["max_dd"], **{str(y): float((1 + v).prod() - 1) for y, v in r.groupby(r.index.year)})
for z in (0, 1, 2, 3, 4, 5): P[z] = (g + t + z * x, line(g + t + z * x, r0["n"] + r2["n"] + (r14["n"] if z else 0)))
x2, r142 = run(("base", 14, "14:00"), nb & ~off); P["14 on only"] = (g + t + 2 * x2, line(g + t + 2 * x2, r0["n"] + r2["n"] + r142["n"]))
for q, v in (("legs 0DTE", (g, r0["n"])), ("legs 2d", (t, r2["n"])), ("legs 14d", (2 * x, r14["n"]))): P[q] = (v[0], line(*v))
print(pd.DataFrame({k: v[1] for k, v in P.items()}).T.round(4).to_string()); print("corr", pd.DataFrame(dict(a=g, b=t, c=x)).corr().round(2).to_string()); out["combo"] = P; pickle.dump(out, open(f"{o}/grid.pkl", "wb"))
