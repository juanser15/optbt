"""What each Meridium app adds: the same seven positions with no signal, with Regimecast only, with Flowcast only and with both. Arguments of filter_study-v1.py plus FULL_RUNS last."""
import glob, importlib.util as u, pickle, sys
import numpy as np, pandas as pd
nr = sys.argv.pop(); m = u.spec_from_file_location("f", "examples/rv/filter_study-v1.py"); f = u.module_from_spec(m); m.loader.exec_module(f)
D, ST, G, o = f.D, f.ST, f.G, f.o; K = pd.read_parquet(o / "contrib.parquet"); K = K[K.s == "condor"]; W = pickle.load(open(o / "wings.pkl", "rb"))
def multi(k, q, z):
    c = K[(K.t == "14:00") & (K.k == k)]; e = G[("condor", "14:00", k)].reset_index().set_index("id").entry; on = q.reindex(c.id.map(e)).fillna(False).to_numpy(bool); return 100 * z * c[on].groupby("day").ret.sum().reindex(D).fillna(0), int(q.reindex(e).fillna(False).sum())
def day(H, q, cap): r = [G[("condor", f"{h}:00", 0)].r.reindex(D).where(q) for h in H]; return sum(x.fillna(0) for x in r) / len(H) / 100 * cap, sum(int(x.notna().sum()) for x in r)
def st(x): e = (1 + x / 100).cumprod(); return dict(cagr=100 * (e.iloc[-1] ** (252 / len(x)) - 1), sharpe=x.mean() / x.std() * 252 ** .5, sortino=x.mean() / np.sqrt((np.minimum(x, 0) ** 2).mean()) * 252 ** .5, vol=x.std() * 252 ** .5, dd=100 * (e / e.cummax().clip(lower=1) - 1).min(), peor=x.min())
al = pd.Series(True, D); R, F = {}, {}
for n, rc, fc in (("none", 0, 0), ("regimecast", 1, 0), ("flowcast", 0, 1), ("both", 1, 1)):
    late, two, gx = (ST.hmm == 1) if rc else al, (ST.hmm == 0) if rc else al, (ST.gex >= 1) if fc else al; lo, hi = ((ST.rich == 0), (ST.rich == 2)) if fc else (al, al); cap = pd.Series(np.where(late & lo, .75, 1.), D)
    L = [day((14, 15), late, cap), day((11, 12, 13), lo, cap), multi(2, two & gx, 1), multi(14, gx, 2)]; hw = sum(W[(t, .10, h)][0] for t in "PC" for h in (10, 11)) / 100 * .18; nh = int(sum(((W[("P", .10, h)][1] > 0) & hi).sum() for h in (10, 11)))
    x = sum(a for a, _ in L) + hw.where(hi, 0); R[n] = dict(trades=sum(b for _, b in L) + nh, **st(x), **{str(y): 100 * ((1 + z / 100).prod() - 1) for y, z in x.groupby(x.index.year)}); F[n] = x
print(pd.DataFrame(R).T.round(2).to_string()); print("control contra la app", st(100 * pd.concat([pd.read_parquet(p).ret for p in glob.glob(f"{nr}/combo-*/daily.parquet")], axis=1).sum(axis=1).reindex(D)))
b = {k: [] for k in ("regimecast sobre nada", "flowcast sobre nada", "regimecast sobre flowcast", "flowcast sobre regimecast")}; X = pd.DataFrame(F).to_numpy(); g = np.random.default_rng(0); n = len(X)
for _ in range(4000):
    i = (g.integers(0, n, n // 21 + 1)[:, None] + np.arange(21)).ravel()[:n] % n; s = X[i].mean(0) / X[i].std(0) * 252 ** .5
    for k, v in zip(b, (s[1] - s[0], s[2] - s[0], s[3] - s[2], s[3] - s[1])): b[k].append(v)
print({k: (np.mean(v).round(2), np.percentile(v, [2.5, 97.5]).round(2)) for k, v in b.items()}); pickle.dump(dict(R=R, F=F), open(o / "appvalue.pkl", "wb"))
