"""Implied over realized as a 0DTE rule: definitions, years, overlap with the HMM and GEX, and what it adds to the Combo. Same arguments as window_study-v1.py plus APP_RUNS last."""
import importlib.util as u, sys
import numpy as np, pandas as pd
ap = sys.argv.pop(); sf = sys.argv.pop(1); m = u.spec_from_file_location("f", "examples/rv/filter_study-v1.py"); f = u.module_from_spec(m); m.loader.exec_module(f)
pd.set_option("display.width", 220); o, D, ST, G = f.o, f.D, f.ST, f.G; H = ("11:00", "12:00", "13:00")
def ps(y, mask):
    ok = y.notna().to_numpy(); v = np.where(ok, y, 0.); k = mask.to_numpy(float); n = f.corr(ok.astype(float), k); a = f.corr(v, k); d = a / n - (v.sum() - a) / (ok.sum() - n); q = d[21:-20]; return (1 + (abs(q) >= abs(d[0])).sum()) / (1 + len(q))
R = {s: pd.concat([G[(s, h, 0)].r.reindex(D) for h in H], axis=1).mean(axis=1) for s in ("condor", "fly")}; r14 = G[("condor", "14:00", 0)].r.reindex(D)
W = pd.read_parquet(o / "win2.parquet"); R["straddle"] = pd.concat([W[(W.h1 == h) & (W.h2 == 16)].set_index("day").st.reindex(D) for h in (11, 12, 13)], axis=1).mean(axis=1)
U = pd.read_csv(sf); U.index = pd.to_datetime(U.date.astype(str)); lr = np.log(f.op.spx_close).diff(); rk = lambda x: x.rolling(253, min_periods=253).apply(lambda w: (w[:-1] < w[-1]).mean(), raw=True)
IV = dict(IV7=100 * U.atm7, IV30=100 * U.atm, VIX=f.op.vix_close); al = lambda x: x.dropna().iloc[x.dropna().index.searchsorted(D) - 1].set_axis(D)
print("definiciones: media por tercio y p del tercio bajo, promedio entradas 11-13 a cierre")
for a, iv in IV.items():
    for n in (5, 10, 21):
        z = f.th(al(rk((iv / (100 * 252 ** .5 * lr.rolling(n).std())).dropna()))); print(a, f"RV{n}", {s: [round(R[s][z == i].mean(), 1) for i in range(3)] + [round(ps(R[s], z == 0), 3)] for s in R})
lo, hi = ST.rich == 0, ST.rich == 2
print("por año, bajo / resto"); print(pd.concat({s: pd.DataFrame({"bajo": R[s][lo].groupby(D[lo].year).mean(), "medio": R[s][ST.rich == 1].groupby(D[ST.rich == 1].year).mean(), "alto": R[s][hi].groupby(D[hi].year).mean()}) for s in R}, axis=1).round(1).to_string(), lo.groupby(D.year).sum().to_dict())
x9 = D != pd.Timestamp("2025-04-09"); print("sin 9-abr-25, alto", {s: round(R[s][hi & x9].mean(), 1) for s in R})
print("cruce HMM"); print(pd.crosstab(ST.rich, ST.hmm)); print({s: R[s].groupby([ST.hmm, ST.rich]).mean().unstack().round(1).to_dict() for s in ("condor",)}); print("condor 14h", r14.groupby([ST.hmm, ST.rich]).mean().unstack().round(1).to_string()); print("cruce GEX condor 11-13"); print(R["condor"].groupby([ST.gex, ST.rich]).mean().unstack().round(1).to_string(), R["condor"].groupby([ST.gex, ST.rich]).count().unstack())
print("condor 2 dias HMM on, GEX>=1 por rich", G[("condor", "14:00", 2)].r.reindex(D)[(ST.hmm == 0) & (ST.gex >= 1)].groupby(ST.rich).agg(["mean", "count"]).round(1).to_dict())
def line(r):
    e = (1 + r).cumprod(); return dict(cagr=e.iloc[-1] ** (252 / len(r)) - 1, sharpe=r.mean() / r.std() * 252 ** .5, vol=r.std() * 252 ** .5, dd=(e / e.cummax().clip(lower=1) - 1).min(), worst=r.min(), **{str(y): (1 + x).prod() - 1 for y, x in r.groupby(r.index.year)})
L = {n: (pd.read_parquet(f"{ap}/{n}-v1/daily.parquet").ret.reindex(D).fillna(0), len(pd.read_parquet(f"{ap}/{n}-v1/trades.parquet", columns=["entry"]))) for n in ("combo-0dte-risk-off", "combo-2-day-risk-on", "combo-14-day-gex")}
C2 = sum(L[n][0] for n in list(L)[:2]); C3 = sum(x[0] for x in L.values()); N2, N3 = sum(L[n][1] for n in list(L)[:2]), sum(x[1] for x in L.values())
leg = lambda s, k, q=1.: pd.concat([G[(s, h, 0)].r.reindex(D) for h in H], axis=1).where(k, np.nan).fillna(0).sum(axis=1) / 30000 * q
nt = lambda k: int(sum(G[("condor", h, 0)].r.reindex(D)[k].notna().sum() for h in H)); T = []
A = {s: leg(s, lo) for s in ("condor", "fly")}
for n, r, k in (("0DTE siempre 11-13", leg("condor", pd.Series(True, D)), nt(pd.Series(True, D))), ("0DTE IV/RV bajo condor", A["condor"], nt(lo)), ("0DTE IV/RV bajo fly", A["fly"], nt(lo)), ("IV/RV bajo y GEX>=1", leg("condor", lo & (ST.gex >= 1)), nt(lo & (ST.gex >= 1))), ("Combo", C2, N2), ("Combo+14d", C3, N3), ("Combo+14d+IVRV", C3 + A["condor"], N3 + nt(lo)), ("Combo+IVRV", C2 + A["condor"], N2 + nt(lo)), ("Combo+14d+IVRV 0.5%", C3 + A["condor"] / 2, N3 + nt(lo))): T.append(dict(n=n, trades=k, **line(r)))
print(pd.DataFrame(T).set_index("n").round(4).to_string()); print("corr con combo+14", round(A["condor"].corr(C3), 2))
b = line(C3 + A["condor"])["sharpe"]; k = lo.to_numpy(); Z = [line(C3 + leg("condor", pd.Series(np.roll(k, s), D)))["sharpe"] for s in range(21, len(D) - 20, 3)]; print("placebo: % de copias corridas que igualan", np.mean(np.array(Z) >= b).round(3), "mediana", np.median(Z).round(2))
off = ST.hmm == 1; x0 = L["combo-0dte-risk-off"][0]; x0s = x0.where(~hi, 0); print("Combo 0DTE sin IV/RV alto", line(x0)["sharpe"], line(x0s)["sharpe"], int((off & hi).sum()), {k: round(v, 4) for k, v in line(C3 - x0 + x0s).items()})
