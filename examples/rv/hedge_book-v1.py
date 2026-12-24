"""The Combo with a long leg that has its own signal: Sortino and tail numbers, equal premium spent, past-only choice, shock by hour and a joint cap. Args: filter_study-v1.py arguments plus NEW_RUNS last."""
import importlib.util as u, pickle, sys
import numpy as np, pandas as pd
from optbt.structures.sources import HourSource
nr = sys.argv.pop(); m = u.spec_from_file_location("f", "examples/rv/filter_study-v1.py"); f = u.module_from_spec(m); m.loader.exec_module(f)
pd.set_option("display.width", 230); D, ST, G, o = f.D, f.ST, f.G, f.o; W = pickle.load(open(o / "wings.pkl", "rb")); E = pickle.load(open(o / "expo.pkl", "rb")); F, r = E["F2"], E["r"]; C = F.sum(axis=1); big = r.abs() > 2; x9 = D != pd.Timestamp("2025-04-09")
def st(x):
    e = (1 + x / 100).cumprod(); dd = np.sqrt((np.minimum(x, 0) ** 2).mean()); return dict(cagr=100 * (e.iloc[-1] ** (252 / len(x)) - 1), sharpe=x.mean() / x.std() * 252 ** .5, sortino=x.mean() / dd * 252 ** .5, vol=x.std() * 252 ** .5, vol_baja=dd * 252 ** .5, dd=100 * (e / e.cummax().clip(lower=1) - 1).min(), peor=x.min(), es5=x[x <= x.quantile(.05)].mean(), asim=x.skew(), mejor=x.max(), d2=x[big.reindex(x.index)].mean(), d2neg=x[big.reindex(x.index) & (r.reindex(x.index) < 0)].mean())
js = {"5d 10h": [("P", .05, 10), ("C", .05, 10)], "10d 10h": [("P", .10, 10), ("C", .10, 10)], "10d 10-11h": [(t, .10, h) for t in "PC" for h in (10, 11)], "5d 10-11h": [(t, .05, h) for t in "PC" for h in (10, 11)], "put 10d 10h": [("P", .10, 10)], "25d 10-11h": [(t, .25, h) for t in "PC" for h in (10, 11)]}
Y = {n: (sum(W[j][0] for j in v) / 100, sum(W[j][1].fillna(0) for j in v) / 100) for n, v in js.items()}; Q = {"siempre": pd.Series(True, D), "IV/RV alto": ST.rich == 2, "GEX bajo": ST.gex == 0, "risk-off": ST.hmm == 1}
def leg(n, g, B): y, k = Y[n]; q = Q[g] if isinstance(g, str) else g; z = B / 252 / (k * q).mean(); return z * y.where(q, 0), z, int((q & (k > 0)).sum())
T = [dict(que="Combo solo", regla="", gasto=0, **st(C))]
for B in (1, 2, 3.6):
    for n in Y:
        for g in Q: y, z, k = leg(n, g, B); T.append(dict(que=n, regla=g, gasto=B, dias=k, noc=z, solo=y.mean() * 252, **st(C + y)))
T = pd.DataFrame(T); print("1. mismo gasto en primas por año (% de la cuenta)"); print(T[(T.gasto.isin([0, 2])) | T.que.isin(["10d 10-11h", "5d 10h"])].round(2).to_string())
best = ("10d 10-11h", "IV/RV alto"); print("\n2. sin 9-abr-25 y sin los 5 mejores dias de la cobertura")
for n, g in (best, ("5d 10h", "siempre"), ("10d 10-11h", "siempre"), ("5d 10-11h", "IV/RV alto"), ("25d 10-11h", "IV/RV alto")):
    y, z, k = leg(n, g, 2); t5 = ~D.isin(y.nlargest(5).index)
    for nm, q in (("todo", np.ones(len(D), bool)), ("sin 9abr", x9), ("sin 5", t5)): a, b = st(C[q]), st((C + y)[q]); print(n, g, nm, {k: (round(a[k], 2), round(b[k], 2)) for k in ("cagr", "sharpe", "sortino", "dd", "peor", "es5")})
    print("   por año cobertura %", y.groupby(y.index.year).sum().round(2).to_dict())
n, g = best; y0, z0, _ = leg(n, g, 2); k0 = Q[g].to_numpy(); pl = [st(C + leg(n, pd.Series(np.roll(k0, s), D), 2)[0]) for s in range(21, len(D) - 20, 5)]; b = st(C + y0); print("placebo", {k: round(np.mean([p[k] >= b[k] for p in pl]), 3) for k in ("sharpe", "sortino", "cagr")})
mon = pd.PeriodIndex(D, freq="M"); O = D >= "2024-01-01"; yy, kk = Y[n]; wf = pd.Series(False, D); pick = []
for p in mon[O].unique():
    a = D < p.start_time; e = {v: yy[a & (ST.rich == v)].sum() / kk[a & (ST.rich == v)].sum() for v in (0, 1, 2)}; v = max(e, key=e.get); pick.append(v); wf |= pd.Series(mon == p, D) & (ST.rich == v) & (e[v] > 0)
print("3. walk-forward desde 2024: tercio elegido", pd.Series(pick).value_counts().to_dict(), "neto % prima", round(100 * yy[wf].sum() / kk[wf].sum(), 1), "sin 9abr", round(100 * yy[wf & x9].sum() / kk[wf & x9].sum(), 1), "siempre", round(100 * yy[O].sum() / kk[O].sum(), 1), "| fijo IV/RV alto", round(100 * yy[Q[g] & O].sum() / kk[Q[g] & O].sum(), 1))
cond = (ST.rich == 0) | (ST.hmm == 1); lg = ST.rich == 2; print("4. calendario: solo condor 0DTE", int((cond & ~lg).sum()), "solo convexidad", int((lg & ~cond).sum()), "los dos", int((cond & lg).sum()), "ninguno", int((~cond & ~lg).sum()))
names = {"0DTE risk-off": ["combo-0dte-risk-off-14h", "combo-0dte-risk-off-15h"], "2 dias": ["combo-2-day-risk-on"], "14 dias": ["combo-14-day-gex"], "IV/RV bajo": [f"combo-0dte-iv-rv-{h}h" for h in (11, 12, 13)]}
TR = pd.concat([pd.read_parquet(f"{nr}/{a}-v1/trades.parquet").assign(leg=k) for k, v in names.items() for a in v], ignore_index=True); TR["nav"] = TR.pnl / TR.ret; TR["nav"] = TR.nav.where(np.isfinite(TR.nav) & (TR.nav > 5e5), 1e6)
TR["L"] = TR.legs.map(lambda s: [(float(a[:2]), a[2], float(a[3:])) for a in s.split()]); S = HourSource(sys.argv[1], "SPXW", sys.argv[2], open_reserved=True); TR["entry"] = pd.to_datetime(TR.entry); TR["expiry"] = pd.to_datetime(TR.expiry); R = []
for d in D:
    a = TR[(TR.entry <= d) & (TR.expiry >= d)]
    if a.empty: continue
    v = S.view(d, sorted(set(a.expiry)))
    for j, mm in enumerate(v.m):
        if mm >= v.end: continue
        for t in a.itertuples():
            if t.entry == d and t.entry_m > mm: continue
            q, ty, K = (np.array(z) for z in zip(*t.L)); b = v._px(t.expiry, ty, K, j)
            if b is None: continue
            u_ = {}
            for s in (-.02, -.01, .01, .02): u_[s] = 1e4 * t.lots * ((q * ((1 + s) * v._px(t.expiry, ty, K / (1 + s), j)[0] - b[0])).sum()) / t.nav
            R.append((d, 10 + j, t.leg, *u_.values()))
R = pd.DataFrame(R, columns=["d", "h", "leg", "m2", "m1", "p1", "p2"]); R.to_parquet(o / "shock.parquet"); g3 = R.groupby(["d", "h", "leg"])[["m2", "m1", "p1", "p2"]].sum().reset_index(); tot = R.groupby(["d", "h"])[["m2", "m1", "p1", "p2"]].sum()
print("\n5. golpe instantaneo de SPX sobre la cartera, % de la cuenta"); print("promedio por pata cuando esta abierta, -1% / +1%"); print(g3.pivot_table(index="leg", columns="h", values="m1").round(2).to_string()); print(g3.pivot_table(index="leg", columns="h", values="p1").round(2).to_string())
w = tot[["m1", "p1"]].min(axis=1).unstack(); print("total, el peor de los dos lados: media", w.mean().round(2).to_dict(), "p5", w.quantile(.05).round(2).to_dict(), "peor", w.min().round(2).to_dict()); w2 = tot[["m2", "p2"]].min(axis=1).unstack(); print("con 2%: media", w2.mean().round(2).to_dict(), "peor", w2.min().round(2).to_dict())
both = (ST.rich == 0) & (ST.hmm == 1); print("dias con las dos 0DTE, 15h, golpe 1%:", w[15].reindex(D)[both].mean().round(2), "resto risk-off", w[15].reindex(D)[(ST.hmm == 1) & ~both].mean().round(2))
print("\n6. tope conjunto 0DTE"); U = {}
for cap in (2, 1.5, 1): z = pd.Series(np.where(both, cap / 2, 1.), D); X = C - F["0DTE risk-off"] * (1 - z) - F["IV/RV bajo"] * (1 - z); U[f"tope {cap}%"] = st(X); U[f"tope {cap}% + convexidad"] = st(X + y0)
print(pd.DataFrame(U).T.round(2).to_string()); print("dias con las dos", int(both.sum()), "media", C[both].mean().round(3), "peor", C[both].min().round(2))
pickle.dump(dict(C=C, y0=y0, z0=z0, T=T, U=U), open(o / "hedge.pkl", "wb"))
