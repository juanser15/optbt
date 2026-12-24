"""Joint test of each condition and walk-forward use as filters. Same arguments as filter_study-v1.py."""
import importlib.util as u
import pickle

import numpy as np
import pandas as pd

from optbt.structures.engine import stats
m = u.spec_from_file_location("f", "examples/rv/filter_study-v1.py"); f = u.module_from_spec(m); m.loader.exec_module(f)
D, G, o = f.D, f.G, f.o
K = pd.read_parquet(o / "contrib.parquet"); KG = {j: x for j, x in K.groupby(["s", "t", "k"])}
SH = {j: f.states(j) for j in f.JOBS}

# ---- one p-value per condition and block: sum of squared z over all its cells, same shift for every strategy ----
B = {"0DTE": lambda k: k == 0, "1-3 dias": lambda k: 1 <= k <= 3, "7-30 dias": lambda k: k >= 7}; J = []
for b, w in B.items():
    for c in list(f.ST) + ["move", "price"]:
        q2 = 0
        for j in f.JOBS:
            if not w(j[2]) or c not in SH[j]: continue
            r = G[j].r.reindex(D); ok = r.notna().to_numpy(); y = np.where(ok, r, 0.0)
            for z in sorted(SH[j][c].dropna().unique()):
                x = (SH[j][c] == z).to_numpy(float); n = f.corr(ok.astype(float), x)
                if n[0] < 20: continue
                a = f.corr(y, x); N, Y = ok.sum(), y.sum()
                with np.errstate(all="ignore"): d = np.nan_to_num(a / n - (Y - a) / (N - n))
                q2 = q2 + (d / d[21:-20].std()) ** 2
        if np.ndim(q2): J.append(dict(b=b, c=c, p=(1 + (q2[21:-20] >= q2[0]).sum()) / (len(q2) - 40)))
J = pd.DataFrame(J).pivot(index="c", columns="b", values="p")[list(B)]; print(J.round(3).to_string())


# ---- walk-forward ----
def past_dev(j, c, d0, n0=60):
    """shrunk deviation of each state from the overall mean, trades already settled before d0"""
    g = G[j]; g = g[g.exit < d0]; s = SH[j][c].reindex(g.index); mu = g.r.mean()
    return mu, {z: (len(x) / (len(x) + n0)) * (x.mean() - mu) for z, x in g.r.groupby(s)}


ms = [d for i, d in enumerate(D) if d >= pd.Timestamp("2024-01-01") and d.month != D[i - 1].month]; O = D[D >= ms[0]]


def wf(j, cs):
    """one mask per condition plus the joint one, on the sessions from 2024"""
    S = SH[j]; one = {c: pd.Series(False, O) for c in cs}; joint = pd.Series(False, O); sc = pd.Series(np.nan, O)
    for i, d0 in enumerate(ms):
        dd = O[(O >= d0) & (O < (ms[i + 1] if i + 1 < len(ms) else pd.Timestamp("2100")))]; tot = np.zeros(len(dd))
        for c in cs:
            mu, dv = past_dev(j, c, d0); v = S[c].reindex(dd).map(dv).fillna(0.0).to_numpy(); one[c][dd] = mu + v > 0; tot += v
        sc[dd] = mu + tot / len(cs) ** .5; joint[dd] = sc[dd] > 0
    return one, joint, sc


def daily(j, mask=None):
    c = KG[j]; e = c.id.map(G[j].reset_index().set_index("id").entry); c = c[e.notna() & (e >= O[0])]; e = e[c.index]
    if mask is not None: c = c[mask.reindex(e).to_numpy(bool)]
    return c.groupby("day").ret.sum().reindex(O, fill_value=0.0), c.id.nunique()


def line(r, n):
    s = stats(r); return dict(n=n, cagr=s["cagr"], sharpe=s["sharpe"], vol=s["vol"], dd=s["max_dd"])


def luck(j, mask, ref):                                                # share of shifted copies of the mask with at least this Sharpe
    v = mask.to_numpy(); z = [line(*daily(j, pd.Series(np.roll(v, k), O)))["sharpe"] or -9 for k in range(21, len(v) - 20, 7)]; return float(np.mean(np.array(z) >= ref))


if __name__ == "__main__":
    R = []; keep = {}
    for j in [(s, t, k) for s in ("condor", "fly") for t, k in (("11:00", 0), ("13:00", 0), ("14:00", 0), ("15:00", 0), ("14:00", 1), ("14:00", 2), ("14:00", 3), ("14:00", 7), ("14:00", 14), ("14:00", 30))]:
        cs = list(SH[j]); one, joint, sc = wf(j, cs); b = line(*daily(j)); R.append(dict(j=j, f="siempre", **b))
        for c in cs: R.append(dict(j=j, f=c, **line(*daily(j, one[c]))))
        l = line(*daily(j, joint)); R.append(dict(j=j, f="todas", **l, luck=luck(j, joint, l["sharpe"] or -9))); keep[j] = (joint, sc)
    R = pd.DataFrame(R); R["sharpe"] = R.sharpe.astype(float); pickle.dump(dict(R=R, J=J, keep=keep), open(o / "wf.pkl", "wb"))
    print(R.pivot(index="f", columns="j", values="sharpe").round(2).to_string()); print(R[R.f.isin(["siempre", "todas"])].round(4).to_string())
    P = R.pivot(index="f", columns="j", values="sharpe"); print("mejora media de Sharpe", P.sub(P.loc["siempre"]).mean(axis=1).round(2).to_dict(), "\nen cuantas mejora", (P > P.loc["siempre"]).sum(axis=1).to_dict())
    # ---- trend: sell the side the morning leaves behind, or the side it runs into ----
    print("TENDENCIA: vender el lado que el mercado deja atras (a favor) o hacia donde va (en contra), % del riesgo por trade")
    for h in (11, 12, 13, 14):
        mv = f.MV[h].reindex(D); p, c = (G[(s, f"{h}:00", 0)].r.reindex(D) for s in ("put", "call")); a = pd.Series(np.where(mv > 0, p, c), D); e = pd.Series(np.where(mv > 0, c, p), D)
        big = SH[("put", f"{h}:00", 0)]["move"]; g = f.ST.gex
        nx = (f.A.C / f.A[f"F{h}"] - 1).reindex(D) * np.sign(mv) * 1e4
        for z, nm in ((0, "GEX bajo"), (1, "medio"), (2, "alto")):
            for bb, bn in ((None, "todos"), (2, "manana grande")):
                q = (g == z) & ((big == bb) if bb is not None else True); x = (a - e)[q].dropna(); print(h, f"{nm:9s}{bn:14s} n {len(x):4d} a favor {a[q].mean():+.2f} en contra {e[q].mean():+.2f} dif t {x.mean() / x.std() * len(x) ** .5:+.2f} | SPX sigue {100 * (nx[q] > 0).mean():.0f}% {nx[q].mean():+.1f} pb t {nx[q].mean() / nx[q].std() * q.sum() ** .5:+.2f}")
