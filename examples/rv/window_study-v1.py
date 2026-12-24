"""Premium by window of the day, trend or reversal by hour, and implied against realized by tenor and state. Same arguments as filter_study-v1.py plus SURFACE.csv first."""
import importlib.util as u, sys
import numpy as np, pandas as pd
sf = sys.argv.pop(1); m = u.spec_from_file_location("f", "examples/rv/filter_study-v1.py"); f = u.module_from_spec(m); m.loader.exec_module(f)
pd.set_option("display.width", 220); o, D, ST = f.o, f.D, f.ST; W = pd.read_parquet(o / "win.parquet"); A = f.A.reindex(D); op = f.op.reindex(D)
W["st"] = 100 * (W.S1 - W.S2) / W.S1; W["sh"] = 100 * (W.S1 - W.S2 + W.hedge) / W.S1; fee = np.where(W.h2 == W.h1.max() + 1, .026, .052); W["co"] = 100 * (W.C1 - W.C2 - fee) / (W.w - W.C1 + .026)
W = W[W.S1 > 1]; tt = lambda x: x.mean() / x.std() * x.count() ** .5
def pshift(y, mask):                                                  # mean inside the state minus outside, against every time shift of the state
    ok = y.notna().to_numpy(); v = np.where(ok, y, 0.); k = mask.to_numpy(float); n = f.corr(ok.astype(float), k); a = f.corr(v, k); d = a / n - (v.sum() - a) / (ok.sum() - n); q = d[21:-20]; return d[0], (1 + (abs(q) >= abs(d[0])).sum()) / (1 + len(q))
print("A. PRIMA POR VENTANA, todos los dias"); 
for c, nm in (("st", "straddle vendido, % de la prima"), ("sh", "straddle con delta hedge horario"), ("co", "condor 15/5, % del riesgo")):
    g = W.groupby(["h1", "h2"])[c]; print(nm); print(g.mean().unstack().round(1).to_string()); print("t"); print(g.apply(tt).unstack().round(1).to_string())
print("\nA2. por estado: condor y straddle, entrada x hora -> cierre 16, y ventanas de mañana / tarde")
WI = [(10, 12), (10, 13), (10, 16), (11, 16), (12, 16), (13, 16), (14, 16), (15, 16), (12, 14)]
for c in ("co", "st"):
    for s in ("rich", "gex", "hmm", "skew", "slope", "level"):
        t = []
        for a, b in WI:
            y = W[(W.h1 == a) & (W.h2 == b)].set_index("day")[c].reindex(D); g = y.groupby(ST[s]).mean(); lo, hi = ST[s].min(), ST[s].max(); t.append(dict(v=f"{a}-{b}", **{f"z{int(z)}": g[z] for z in g.index}, p_lo=pshift(y, ST[s] == lo)[1], p_hi=pshift(y, ST[s] == hi)[1]))
        print(c, s); print(pd.DataFrame(t).set_index("v").round(3).T.to_string())
print("\nB. TENDENCIA O REVERSION"); P = pd.DataFrame({9: op.spx_open, **{h: A[f"F{h}"] for h in range(10, 16)}, 16: A.C}); B = []
STS = {"todos": pd.Series(True, D)} | {f"{s}={int(z)}": ST[s] == z for s in ("gex", "hmm", "skew", "rich") for z in sorted(ST[s].dropna().unique())}
for h in range(10, 16):
    r1, r2 = np.log(P[h] / P[9]), np.log(P[16] / P[h]); big = r1.abs() > r1.abs().rolling(60, min_periods=20).median().shift()
    for n, q in STS.items():
        x, y = r1[q], r2[q]; k = x.notna() & y.notna(); x, y = x[k], y[k]; B.append(dict(h=h, e=n, n=len(x), corr=np.corrcoef(x.rank(), y.rank())[0, 1], sigue=(np.sign(x) == np.sign(y)).mean() * 100, sigue_grande=(np.sign(x) == np.sign(y))[big[x.index]].mean() * 100))
B = pd.DataFrame(B); print("correlacion de rango: desde apertura hasta h contra h hasta cierre"); print(B.pivot(index="e", columns="h", values="corr").reindex(STS).round(2).to_string()); print("n", B[B.h == 12].set_index("e").n.to_dict()); print("% mismo signo"); print(B.pivot(index="e", columns="h", values="sigue").reindex(STS).round(0).to_string()); print("% mismo signo, mañana grande"); print(B.pivot(index="e", columns="h", values="sigue_grande").reindex(STS).round(0).to_string())
r = np.log(P).diff(axis=1).iloc[:, 1:]; E = {}
for n, q in STS.items():
    x = r[q].dropna(); E[n] = {f"{b-1}-{b}": np.corrcoef(x[b - 1].rank(), x[b].rank())[0, 1] if b > 10 else np.nan for b in range(10, 17)} | dict(VR=(x.sum(axis=1) ** 2).mean() / (x ** 2).sum(axis=1).mean(), eficiencia=(x.sum(axis=1).abs() / x.abs().sum(axis=1)).mean())
print("hora contra hora anterior; VR>1 tendencia, <1 reversion"); print(pd.DataFrame(E).T.round(2).to_string())
rng = np.random.default_rng(0); x = r.dropna(); sg = [((v := x.to_numpy() * rng.choice([-1, 1], x.shape)).sum(1) ** 2).mean() / (v ** 2).sum(1).mean() for _ in range(2000)]; print("VR azar 95%", np.percentile(sg, [2.5, 97.5]).round(3))
print("% del movimiento cuadrado por hora"); print(pd.DataFrame({n: (r[q] ** 2).mean() / (r[q] ** 2).mean().sum() * 100 for n, q in STS.items()}).T.round(0).to_string())
print("\nC. VRP POR PLAZO"); N = pd.read_parquet(o / "ten.parquet"); N["v"] = 100 * (1 - N.pay / N.S); N["m"] = N.pay / N.S
rows = [dict(k=k, n=len(x), prima_bp=1e4 * (x.S / x.F).mean(), movimiento_bp=1e4 * (x.pay / x.F).mean(), ratio=x.pay.sum() / x.S.sum(), vendido=x.v.mean(), gana=(x.v > 0).mean() * 100, **{f"rich{z}": x.set_index("day").v.reindex(D)[ST.rich == z].mean() for z in (0, 1, 2)}, **{f"gex{z}": x.set_index("day").v.reindex(D)[ST.gex == z].mean() for z in (0, 1, 2)}, **{f"hmm{z}": x.set_index("day").v.reindex(D)[ST.hmm == z].mean() for z in (0, 1)}) for k, x in N.groupby("k")]; print(pd.DataFrame(rows).set_index("k").round(2).to_string())
U = pd.read_csv(sf); U.index = pd.to_datetime(U.date.astype(str)); C0 = f.op.spx_close if "spx_close" in f.op else None; lr = np.log(C0).diff(); rv = lambda n: 100 * 252 ** .5 * lr.rolling(n).std()
G = pd.DataFrame({"iv7": 100 * U.atm7, "iv30": 100 * U.atm, "iv90": 100 * U.atm90, "rv10": rv(10), "rv21": rv(21), "f5": 100 * (252 * (lr ** 2).rolling(5).mean().shift(-5)) ** .5, "f21": 100 * (252 * (lr ** 2).rolling(21).mean().shift(-21)) ** .5, "f63": 100 * (252 * (lr ** 2).rolling(63).mean().shift(-63)) ** .5}).loc["2023":"2026-12-04"]
raw = G.iv7 / G.rv10; rk = lambda x: x.rolling(253, min_periods=253).apply(lambda w: (w[:-1] < w[-1]).mean(), raw=True); full = 100 * U.atm7 / rv(10); z = f.th(rk(full.dropna())).reindex(G.index)
print("medias", G.mean().round(1).to_dict(), "iv>rv futura %", {a: round(100 * (G[a] > G[b])[G[b].notna()].mean()) for a, b in (("iv7", "f5"), ("iv30", "f21"), ("iv90", "f63"))}); print("por tercio de IV7/RV10 (al cierre)"); print(G.assign(ratio=raw).groupby(z).mean().round(1).to_string()); print("coincide con el estado usado", (z.shift().reindex(D) == ST.rich).mean().round(3))
Path = o; W.to_parquet(o / "win2.parquet"); G.to_parquet(o / "vrp.parquet"); P.to_parquet(o / "path.parquet")
