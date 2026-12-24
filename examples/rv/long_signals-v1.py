"""Signals for the long side. Asymmetry of SPX moves inside the day, every wing bought at each hour by state, and a past-only rule. Same arguments as filter_study-v1.py."""
import importlib.util as u, pickle, sys
import numpy as np, pandas as pd
from optbt.structures.engine import run_many
from optbt.structures.sources import HourSource
from optbt.structures.spec import StructureSpec
m = u.spec_from_file_location("f", "examples/rv/filter_study-v1.py"); f = u.module_from_spec(m); m.loader.exec_module(f)
pd.set_option("display.width", 230); D, ST, o = f.D, f.ST, f.o; P = pd.read_parquet(o / "path.parquet"); P.columns = [int(c) for c in P.columns]; h = 100 * np.log(P).diff(axis=1).iloc[:, 1:]
c = f.op.spx_close; dly = (100 * np.log(c / c.shift())).reindex(D); on = 100 * np.log(P[9] / c.shift().reindex(D)); x9 = D != pd.Timestamp("2025-04-09")
def asy(x): x = x.dropna(); s = x.std(); return dict(n=len(x), asimetria=x.skew(), semivar_baja_sobre_suba=(np.minimum(x, 0) ** 2).sum() / (np.maximum(x, 0) ** 2).sum(), caidas_3s=int((x < -3 * s).sum()), subas_3s=int((x > 3 * s).sum()), peor=x.min(), mejor=x.max(), p1=x.quantile(.01), p99=x.quantile(.99))
T = {}
for nm, q in (("", np.ones(len(D), bool)), (" sin 9-abr-25", x9)): T |= {"diario" + nm: asy(dly[q]), "noche" + nm: asy(on[q]), "apertura a cierre" + nm: asy(h.sum(axis=1)[q]), "por hora" + nm: asy(h[q].stack())}
print("1. ASIMETRIA"); print(pd.DataFrame(T).T.round(2).to_string())
H = h[x9]; nx = pd.concat([pd.DataFrame(dict(r=H[a], y=H[a + 1].abs())) for a in range(10, 16)]).dropna(); s = nx.r.std(); print("tamaño de la hora siguiente segun la actual (%)", nx.y.groupby(pd.cut(nx.r, [-9, -2 * s, -s, s, 2 * s, 9], labels=["caida >2s", "caida 1-2s", "normal", "suba 1-2s", "suba >2s"])).agg(["mean", "count"]).round(3).to_dict())
def sp(t, q, hh): return StructureSpec.from_dict(dict(root="SPXW", legs=[dict(type=t, qty=1, by="delta", value=q)], dte=dict(target=0, min=0, max=0), entry=dict(time=f"{hh}:00"), size=dict(kind="notional", value=100)))
p = o / "wings.pkl"
if not p.exists():
    J = [(t, q, hh) for t in "PC" for q in (.05, .10, .25) for hh in (10, 11, 12, 13, 14)]
    pickle.dump({j: (10000 * r.daily.ret.reindex(D).fillna(0), 1e4 * (r.trades.set_index("entry").premium.abs() / r.trades.set_index("entry").spot).reindex(D)) for j, r in zip(J, run_many([sp(*j) for j in J], HourSource(sys.argv[1], "SPXW", sys.argv[2], open_reserved=True), "2023-01-01", "2026-12-04"))}, open(p, "wb"))
W = pickle.load(open(p, "rb")); print("\n2. CADA ALA COMPRADA SIEMPRE: bp por dia, neto % de la prima"); print(pd.DataFrame({j: dict(bp=y.mean(), prima=k.mean(), neto=100 * y.sum() / k.sum(), t=y.mean() / y.std() * len(y) ** .5, sin_9abr=100 * y[x9].sum() / k[x9].sum()) for j, (y, k) in W.items()}).T.round(2).to_string())
def ps(y, mk): v = y.fillna(0).to_numpy(); k = mk.to_numpy(float); n = k.sum(); a = f.corr(v, k); d = a / n - (v.sum() - a) / (len(v) - n); q = d[21:-20]; return (1 + (q >= d[0]).sum()) / (1 + len(q))
ST = ST.copy(); ST["move"] = f.th(f.M[10].reindex(D)); print("\n3. SEÑALES: neto % de la prima por estado; p = suerte (una cola)"); X = []
for nm, js in (("strangle 5d 10h", [("P", .05, 10), ("C", .05, 10)]), ("strangle 10d 10h", [("P", .10, 10), ("C", .10, 10)]), ("strangle 25d 10h", [("P", .25, 10), ("C", .25, 10)]), ("strangle 10d 11h", [("P", .10, 11), ("C", .10, 11)]), ("put 10d 10h", [("P", .10, 10)]), ("call 10d 10h", [("C", .10, 10)])):
    y, k = sum(W[j][0] for j in js), sum(W[j][1] for j in js)
    for s in ST:
        for z in sorted(ST[s].dropna().unique()): q = (ST[s] == z); X.append(dict(que=nm, s=s, z=int(z), n=int(q.sum()), neto=100 * y[q].sum() / k[q].sum(), bp=y[q].mean(), p=ps(y, q), sin9=100 * y[q & x9].sum() / k[q & x9].sum(), top3=100 * (y[q].sum() - y[q].nlargest(3).sum()) / k[q].sum()))
X = pd.DataFrame(X); print(X.pivot(index=["s", "z"], columns="que", values="neto").round(0).join(X.pivot(index=["s", "z"], columns="que", values="p").round(2).add_prefix("p ")).to_string()); print("mejores por p"); print(X.sort_values("p").head(18).round(2).to_string()); print("celdas", len(X), "p<5%", (X.p < .05).mean().round(3))
G2 = {"GEX bajo": ST.gex == 0, "IV/RV alto": ST.rich == 2, "risk-off": ST.hmm == 1, "GEX bajo e IV/RV alto": (ST.gex == 0) & (ST.rich == 2), "GEX bajo y risk-off": (ST.gex == 0) & (ST.hmm == 1), "IV/RV alto o GEX bajo": (ST.gex == 0) | (ST.rich == 2), "no IV/RV bajo": ST.rich != 0}
print("\n4. COMBINACIONES"); print(pd.DataFrame([dict(que=nm, regla=g, n=int(q.sum()), neto=100 * y[q].sum() / k[q].sum(), bp=y[q].mean(), p=ps(y, q), sin9=100 * y[q & x9].sum() / k[q & x9].sum(), top3=100 * (y[q].sum() - y[q].nlargest(3).sum()) / k[q].sum()) for nm, js in (("5d 10h", [("P", .05, 10), ("C", .05, 10)]), ("10d 10h", [("P", .10, 10), ("C", .10, 10)]), ("25d 10h", [("P", .25, 10), ("C", .25, 10)]), ("25d 11h", [("P", .25, 11), ("C", .25, 11)])) for y, k in [(sum(W[j][0] for j in js), sum(W[j][1] for j in js))] for g, q in G2.items()]).round(2).to_string())
