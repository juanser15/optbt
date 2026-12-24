"""Move against price by state, the plain GEX rule by tenor and year, and extra filters on Combo Signals Condor. Same arguments as filter_study-v1.py."""
import importlib.util as u, pickle, sys
import numpy as np, pandas as pd
m = u.spec_from_file_location("w", "examples/rv/filter_walkforward-v1.py"); w = u.module_from_spec(m); m.loader.exec_module(w)
f, D, G, O = w.f, w.D, w.G, w.O; A = f.A.reindex(D); raw = f.op.reindex(D); V = {}
V["rango del dia"] = 100 * (raw.spx_high / raw.spx_low - 1)
for h in (11, 14): V[f"mov {h}"] = 1e4 * (A.C / A[f"F{h}"] - 1).abs(); V[f"precio {h}"] = 1e4 * A[f"S{h}"] / A[f"F{h}"]
V = pd.DataFrame(V); out = {}
S = f.states(("condor", "14:00", 0))
for c in S:
    g = V.groupby(S[c]).mean(); lo, hi = g.index.min(), g.index.max(); out[c] = dict(n0=int((S[c] == lo).sum()), n1=int((S[c] == hi).sum()), **{k: g.loc[hi, k] / g.loc[lo, k] - 1 for k in V}, **{f"q{h}": (g[f"mov {h}"] / g[f"precio {h}"]).round(3).tolist() for h in (11, 14)})
X = pd.DataFrame(out).T; print("ultimo estado contra el primero"); print(X.to_string())
print("GEX niveles", V.groupby(S.gex).mean().round(2).to_string())
v2 = V.join(S); print("rango por GEX x skew"); print(v2.pivot_table(index="skew", columns="gex", values="rango del dia").round(2)); print("rango GEX x slope"); print(v2.pivot_table(index="slope", columns="gex", values="rango del dia").round(2), v2.pivot_table(index="slope", columns="gex", values="rango del dia", aggfunc="count"))


def d_all(j, mask, days=D, z=1.0):
    c = w.KG[j]; e = c.id.map(G[j].reset_index().set_index("id").entry); q = e.notna(); c = c[q]; k = mask.reindex(e[q]).fillna(False).to_numpy(bool) & e[q].isin(days).to_numpy(); c = c[k]
    return z * c.groupby("day").ret.sum().reindex(days, fill_value=0.0), c.id.nunique()


T = pd.Series(True, D); nb = S.gex >= 1; rows = []
for s in ("condor", "fly"):
    for k in (0, 1, 2, 3, 7, 14, 30):
        j = (s, "14:00", k)
        for nm, q in (("siempre", T), ("sin GEX bajo", nb), ("GEX alto", S.gex == 2), ("GEX bajo", S.gex == 0)):
            r, n = d_all(j, q); l = w.line(r, n); l.update(s=s, k=k, regla=nm, r=G[j].r.reindex(D)[q].mean(), **{str(y): float(x.sum()) for y, x in r.groupby(r.index.year)}); rows.append(l)
Q = pd.DataFrame(rows).set_index(["s", "k", "regla"]); print(Q.astype(float).round(4).to_string())
# ---- the Combo with one more filter, walk-forward ----
off = S.hmm == 1; j0, j2 = ("condor", "14:00", 0), ("condor", "14:00", 2); base = {j0: off, j2: ~off & nb}; cs = [c for c in S if c not in ("hmm",)]; C = []
W = {j: w.wf(j, [c for c in w.SH[j] if c != "hmm"]) for j in (j0, j2)}
def book(add):
    r, n = 0, 0
    for j, z in ((j0, 1.0), (j2, 1.0)):                                 # the 2-day run already risks half per trade
        q = base[j].reindex(O); a = add(j); q = q & a if a is not None else q; x, k = d_all(j, q, O, z); r = r + x; n += k
    return r, n
B = book(lambda j: None); l0 = w.line(*B); C.append(dict(f="Combo", **l0)); keep = {"Combo": B[0]}
for c in list(W[j2][0]) + ["price", "todas"]:
    g = lambda j, c=c: W[j][1] if c == "todas" else W[j][0].get(c)
    r, n = book(g); l = w.line(r, n); z = []
    for sh in range(21, len(O) - 20, 7):
        x, _ = book(lambda j: None if g(j) is None else pd.Series(np.roll(g(j).to_numpy(), sh), O)); z.append(w.line(x, 0)["sharpe"] or -9)
    C.append(dict(f=c, **l, luck=float(np.mean(np.array(z) >= l["sharpe"])))); keep[c] = r
C = pd.DataFrame(C); print(C.round(4).to_string())
pickle.dump(dict(X=X, Q=Q, C=C, keep=keep, V=V, S=S), open(f.o / "combo.pkl", "wb"))
