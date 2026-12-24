"""What each condition adds: walk-forward Sharpe of every subset of the features, summarised as the average marginal gain (Shapley value), with a time-shift check.
Two books of 15/5 condors: 0DTE (entries 10:00 to 15:00) and 1 to 14 days (14:00). Each month a state is judged only on closed trades. Same arguments as filter_study-v1.py."""
import importlib.util as u, math, pickle
import numpy as np, pandas as pd
m = u.spec_from_file_location("f", "examples/rv/filter_study-v1.py"); f = u.module_from_spec(m); m.loader.exec_module(f)
D, G = f.D, f.G; KG = {j: x for j, x in pd.read_parquet(f.o / "contrib.parquet").groupby(["s", "t", "k"])}; o0 = D.searchsorted(pd.Timestamp("2024-01-01")); O = D[o0:]; mon = (O.year * 12 + O.month).to_numpy(); ms = np.r_[0, np.flatnonzero(np.diff(mon)) + 1, len(O)]
BOOK = {"0DTE": [("condor", f"{h}:00", 0) for h in range(10, 16)], "1-14 days": [("condor", "14:00", k) for k in (1, 2, 3, 7, 14)]}; pos = pd.Series(np.arange(len(D)), D)


def book(js):
    """M[day, entry] = account return, legs at equal volatility and 1% of daily risk units; r[entry, leg]; exit position"""
    M = np.zeros((len(D), len(D)), np.float32); r = np.full((len(D), len(js)), np.nan); ex = np.full((len(D), len(js)), 10 ** 6)
    for i, j in enumerate(js):
        g = G[j]; c = KG[j]; e = c.id.map(g.reset_index().set_index("id").entry); c, e = c[e.notna()], e[e.notna()]; s = c.groupby("day").ret.sum().reindex(D, fill_value=0).std()
        np.add.at(M, (pos[c.day].to_numpy(), pos[e].to_numpy()), (c.ret / s / len(js) / 100).to_numpy()); r[pos[g.index], i] = g.r / g.r.std(); ex[pos[g.index], i] = pos.reindex(g.exit).fillna(10 ** 6)
    return M[o0:, o0:], r, ex


def devs(r, ex, v, n0=60):
    """walk-forward shrunk deviation of today's state from the average, by session (0 where there is no value)"""
    out, mu = np.zeros(len(O)), np.zeros(len(O))
    for a, b in zip(ms[:-1], ms[1:]):
        k = ex < o0 + a; x = np.where(k, r, np.nan); n1 = max(k.sum(1).max(), 1); mu[a:b] = q = np.nanmean(x)
        for z in np.unique(v[~np.isnan(v)]):
            y = x[v == z]; n = np.isfinite(y).any(1).sum(); d = np.nanmean(y) - q if n else 0.0; out[a:b][v[o0 + a:o0 + b] == z] = n / (n + n0) * d
    return out, mu


def sharpes(M, mu, E):
    """all subsets of the columns of E -> Sharpe"""
    n = E.shape[1]; B = ((np.arange(2 ** n)[:, None] >> np.arange(n)) & 1).astype(np.float32); s = mu[:, None] + (E @ B.T) / np.sqrt(np.maximum(B.sum(1), 1)); R = M @ (s > 0).astype(np.float32)
    return R.mean(0) / np.maximum(R.std(0), 1e-9) * 252 ** .5


def shapley(v, n):
    i = np.arange(2 ** n); size = np.array([bin(x).count("1") for x in i]); w = np.array([math.factorial(k) * math.factorial(n - k - 1) / math.factorial(n) if k < n else 0 for k in range(n + 1)]); out = []
    for k in range(n): a = i[(i >> k) & 1 == 0]; out.append(float((w[size[a]] * (v[a | (1 << k)] - v[a])).sum()))
    return np.array(out)


if __name__ == "__main__":
    F = ["gex", "hmm", "slope", "skew", "level", "rich", "letf", "illiq", "dix", "vc", "cta", "pens"]; rng = np.random.default_rng(7); out = {}
    for b, js in BOOK.items():
        M, r, ex = book(js); V = {c: f.ST[c].to_numpy(float) for c in F}; Z = {c: devs(r, ex, V[c]) for c in F}; mu = Z["gex"][1]; E = np.column_stack([Z[c][0] for c in F]).astype(np.float32); s = sharpes(M, mu.astype(np.float32), E); sh = shapley(s, len(F))
        base = M.sum(1); base = base.mean() / base.std() * 252 ** .5; i = lambda *c: sum(1 << F.index(x) for x in c); rows = []
        for k, c in enumerate(F):
            null = []
            for q in rng.integers(40, len(D) - 40, 30): E2 = E.copy(); E2[:, k] = devs(r, ex, np.roll(V[c], q))[0]; null.append(shapley(sharpes(M, mu.astype(np.float32), E2), len(F))[k])
            rows.append(dict(c=c, shapley=sh[k], alone=s[1 << k] - s[0], on_gex=s[i("gex") | 1 << k] - s[i("gex")], on_both=s[i("gex", "hmm") | 1 << k] - s[i("gex", "hmm")], luck=float(np.mean(np.array(null) >= sh[k]))))
        T = pd.DataFrame(rows).set_index("c").sort_values("shapley", ascending=False); out[b] = dict(T=T, s=s, always=base); print(b, "siempre", round(base, 2), "sin features", round(s[0], 2), "gex", round(s[i("gex")], 2), "hmm", round(s[i("hmm")], 2), "gex+hmm", round(s[i("gex", "hmm")], 2), "todas", round(s[-1], 2), "mediana", round(np.median(s), 2)); print(T.round(2).to_string())
        a = [F[k] for k in range(len(F))]; best = [(round(float(s[j]), 2), [a[k] for k in range(len(F)) if j >> k & 1]) for j in np.argsort(-s)[:5]]; print(best)
        greedy, cur = [], 0
        for _ in range(6): k = max((k for k in range(len(F)) if not cur >> k & 1), key=lambda k: s[cur | 1 << k]); cur |= 1 << k; greedy.append((F[k], round(float(s[cur]), 2)))
        print("paso a paso", greedy); out[b]["greedy"] = greedy
    pickle.dump(out, open(f.o / "value.pkl", "wb"))
