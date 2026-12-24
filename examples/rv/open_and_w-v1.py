"""Two outside ideas on our data. A: 0DTE condor sold in the first minutes and closed within hours (one-minute quotes, Dec 2025 to Dec 2026).
B: the W (short near strangle, long more far strangles) as the hedge of the Combo (hourly, 2023 to Dec 2026). Mid prices, $0.65 a contract. Args: MINUTE_STORE HOURLY MARKET RUNS_DIR"""
import pickle, sys
import numpy as np, pandas as pd
from optbt.intraday.data import MinuteStore
from optbt.structures.engine import run_many
from optbt.structures.sources import HourSource, MinuteSource
from optbt.structures.spec import StructureSpec
mn, hr, mk, o = sys.argv[1:5]; pd.set_option("display.width", 230)
def sp(L, h, out=None, hedge=False): return StructureSpec.from_dict(dict(root="SPXW", legs=[dict(type=t, qty=q, by="delta", value=d) for q, d in L for t in "PC"], dte=dict(target=0, min=0, max=0), entry=dict(time=h), size=dict(kind="notional", value=100), **(dict(exit=dict(mode="time", time=out, dte=0)) if out else {}), **(dict(hedge=dict(mode="interval", every=60, cost=.15)) if hedge else {})))
sh = lambda x: x.mean() / x.std() * 252 ** .5
MS = MinuteSource(MinuteStore(mn, mk, open_reserved=True), "SPXW"); st = {"20/1": [(-1, .2), (1, .01)], "20/5": [(-1, .2), (1, .05)], "15/5": [(-1, .15), (1, .05)]}
J = [(s, a, b) for s in st for a, B in (("09:32", ("10:30", "11:00", "11:50", None)), ("09:35", ("10:30", "11:00", "11:50", None)), ("09:40", ("10:30", "11:00", "11:50", None)), ("13:01", ("14:30", "15:00", "15:50", None)), ("14:00", (None,))) for b in B]
A = []
for j, r in zip(J, run_many([sp(st[s], a, b) for s, a, b in J], MS, "2025-12-01", "2026-12-04")):
    x = 1e4 * r.trades.points / r.trades.spot; A.append(dict(s=j[0], ent=j[1], sal=j[2] or "16:00", n=len(x), bp=x.mean(), t=x.mean() / x.std() * len(x) ** .5, sharpe=sh(x), gana=100 * (x > 0).mean(), peor=x.min(), dd=(x.cumsum() - x.cumsum().cummax()).min()))
A = pd.DataFrame(A); print("A. Sharpe por entrada y salida, 1 minuto, dic-25 a dic-26"); print(A.pivot_table(index=["ent", "sal"], columns="s", values=["sharpe", "bp", "t"]).round(2).to_string()); print(A[(A.s == "20/1")].round(2).to_string())
r = []
for d in MS.days():
    if d < pd.Timestamp("2025-12-01"): continue
    try: v = MS.view(d, [d]); F = pd.Series(v.forward(d), v.m)
    except Exception: continue
    q = np.log(F.reindex(range(5, 386, 10))).diff(); r.append(dict(pre=q[(q.index <= 90)].autocorr(), post=q[q.index > 90].autocorr(), a=(q[q.index <= 90] * q[q.index <= 90].shift()).sum(), va=(q[q.index <= 90] ** 2).sum(), b=(q[q.index > 90] * q[q.index > 90].shift()).sum(), vb=(q[q.index > 90] ** 2).sum()))
r = pd.DataFrame(r); print("autocorrelacion 10 min: antes de 11", round(r.pre.mean() * 100, 1), "despues", round(r.post.mean() * 100, 1), "| ponderada", round(100 * r.a.sum() / r.va.sum(), 1), round(100 * r.b.sum() / r.vb.sum(), 1), "err", round(196 * r.pre.std() / len(r) ** .5, 1), round(196 * r.post.std() / len(r) ** .5, 1), len(r))
H = HourSource(hr, "SPXW", mk, open_reserved=True); w = {"W 40/10 1x2": [(-1, .4), (2, .1)], "W 25/5 1x3": [(-1, .25), (3, .05)], "W 25/5 1x2": [(-1, .25), (2, .05)], "strangle 10d": [(1, .1)], "strangle 5d": [(1, .05)]}
J = [(s, h, g) for s in w for h in ("10:00", "11:00", "14:00") for g in (False, True)]; E = pickle.load(open(f"{o}/expo.pkl", "rb")); C = E["F2"].sum(axis=1); D = C.index; big = E["r"].abs() > 2; bad = C <= C.quantile(.05); B, K = [], {}
def st_(x): e = (1 + x / 100).cumprod(); return dict(cagr=100 * (e.iloc[-1] ** (252 / len(x)) - 1), sharpe=sh(x), vol=x.std() * 252 ** .5, dd=100 * (e / e.cummax().clip(lower=1) - 1).min(), peor=x.min(), es5=x[x <= x.quantile(.05)].mean(), d2=x[big].mean())
for j, z in zip(J, run_many([sp(w[s], h, None, g) for s, h, g in J], H, "2023-01-01", "2026-12-04")):
    y = 100 * z.daily.ret.reindex(D).fillna(0); K[j] = y; B.append(dict(s=j[0], h=j[1], hedge=j[2], n=len(z.trades), bp=100 * y.mean(), t=y.mean() / y.std() * len(y) ** .5, sharpe=sh(y), peor=100 * y.min(), d2=100 * y[big].mean(), malos=100 * y[bad].mean(), corr=y.corr(C)))
print("\nB. cobertura sola, bp del nocional; d2 = dias de mas de 2% ; malos = peor 5% de dias del Combo"); print(pd.DataFrame(B).round(2).to_string())
T = [dict(que="Combo solo", k=0, **st_(C))]
for j, y in K.items():
    for k in (.25, .5, 1, 2): T.append(dict(que=" ".join(map(str, j)), k=k, **st_(C + k * y)))
T = pd.DataFrame(T); print("\nC. Combo + k veces el nocional en cobertura"); print(T[T.k.isin([0, .5, 2])].round(2).to_string()); pickle.dump(dict(A=A, B=B, K=K, T=T), open(f"{o}/w.pkl", "wb"))
