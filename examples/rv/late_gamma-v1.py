"""What a bought 0DTE straddle or strangle costs by hour, and the last half hour on real quotes. Mid prices, held to the 16:00 settlement. Args: RUNS_DIR CBOE_STORE MINUTE_STORE MARKET"""
import sys
import numpy as np, pandas as pd
from optbt.intraday.data import MinuteStore
from optbt.structures.engine import run_many
from optbt.structures.sources import MinuteSource, QuoteHourSource
from optbt.structures.spec import StructureSpec
o, cb, mn, mk = sys.argv[1:5]; pd.set_option("display.width", 220)
W = pd.read_parquet(f"{o}/win.parquet"); W = W[W.S1 > 1]; X = W[W.h2 == 16].copy(); X["precio"] = 1e4 * X.S1 / X.F; X["cobra"] = 1e4 * X.S2 / X.F; g = X.groupby("h1")
T = pd.DataFrame(dict(n=g.size(), precio_pts=g.S1.mean(), precio_bp=g.precio.mean(), cobra_bp=g.cobra.mean())); T["pierde_bp"] = T.precio_bp - T.cobra_bp; T["pierde_%_bolsa"] = 100 * T.pierde_bp / T.precio_bp; T["pierde_%_media_diaria"] = g.apply(lambda x: 100 * (1 - x.S2 / x.S1).mean()); T["err_%"] = g.apply(lambda x: 196 * (x.S2 / x.S1).std() / len(x) ** .5); T["valor_restante_vs_10"] = 100 * T.precio_bp / T.precio_bp.iloc[0]
print("A. straddle ATM comprado y llevado a 16:00, 2023-2026"); print(T.round(2).to_string())
S = {"straddle": [("P", 1, .5), ("C", 1, .5)], "strangle 25d": [("P", 1, .25), ("C", 1, .25)], "strangle 10d": [("P", 1, .10), ("C", 1, .10)]}
def sp(l, h): return StructureSpec.from_dict(dict(root="SPXW", legs=[dict(type=t, qty=q, by="delta", value=d) for t, q, d in l], dte=dict(target=0, min=0, max=0), entry=dict(time=h), size=dict(kind="contracts", value=1), fills=dict(spread_frac=0, commission=0)))
A = []
for nm, src, a, z, H in (("Cboe 2023", QuoteHourSource(cb, "SPXW", mk), "2023-01-01", "2023-08-14", ["10:30", "14:30", "15:30"]), ("1 min 2025-26", MinuteSource(MinuteStore(mn, mk, open_reserved=True), "SPXW"), "2025-12-01", "2026-12-04", ["10:30", "14:30", "15:30", "15:45"])):
    J = [(s, h) for s in S for h in H]
    for (s, h), r in zip(J, run_many([sp(S[s], h) for s, h in J], src, a, z)):
        t = r.trades; A.append(pd.DataFrame(dict(per=nm, s=s, h=h, day=pd.to_datetime(t.entry), m=t.entry_m, prem=t.premium.abs(), pts=t.points, spot=t.spot, end=t.spot_exit)))
A = pd.concat(A); A["cobra"] = A.pts + A.prem; A["r"] = 100 * A.pts / A.prem
def f(x): m = x.pts.mean() / x.prem.mean(); return pd.Series(dict(n=len(x), precio_pts=x.prem.mean(), precio_bp=1e4 * (x.prem / x.spot).mean(), cobra_pts=x.cobra.mean(), neto_pct=100 * m, t=x.pts.mean() / x.pts.std() * len(x) ** .5, gana=100 * (x.pts > 0).mean(), x3=100 * (x.cobra > 3 * x.prem).mean(), mejor_x=(x.cobra / x.prem).max(), sin3=100 * x.pts.sort_values()[:-3].mean() / x.prem.mean()))
print("\nB. cotizaciones reales, por periodo"); print(A.groupby(["s", "h", "per"]).apply(f).round(2).to_string()); print("\njuntos"); print(A[A.h != "15:45"].groupby(["s", "h"]).apply(f).round(2).to_string())
q = A[(A.s == "straddle")].assign(mv=lambda x: 1e4 * (x.end / x.spot - 1).abs()); print("\nmovimiento medio hasta 16:00 en bp", q.groupby(["h", "per"]).mv.agg(["mean", "median", lambda v: v.quantile(.95)]).round(1).to_string())
A.to_parquet(f"{o}/late.parquet")
B = W[(W.h2 == 16)].pivot(index="day", columns="h1", values=["S1", "S2", "C1", "C2", "w", "F"]); N = {}
for h in (10, 11):
    lng = 1e4 * (B[("S2", h)] - B[("S1", h)]) / B[("F", h)]; sh = 1e4 * (B[("C1", 14)] - B[("C2", 14)]) / B[("F", 14)]
    k = (B[("S1", h)] / B[("C1", 14)]).median(); c = pd.Series(1e4 * (B[("F", 14)] / B[("F", h)] - 1)).abs()
    for nm, y in ((f"compra {h}", lng), ("condor 14", sh), (f"compra {h} + 3 condores 14", lng + 3 * sh)): y = y.dropna(); N[nm + f" ({h})"] = dict(n=len(y), media_bp=y.mean(), sharpe=y.mean() / y.std() * 252 ** .5, peor=y.min(), p5=y.quantile(.05), mejor=y.max())
print("\nC. comprar temprano y vender tarde, bp del SPX por dia"); print(pd.DataFrame(N).T.round(2).to_string())
