"""The final Combo with each used signal switched off, and with each unused signal added by a rule that only sees past data. Arguments of filter_study-v1.py plus FULL_RUNS last."""
import contextlib, importlib.util as u, io, pickle, sys, warnings; warnings.simplefilter("ignore", FutureWarning)
import numpy as np, pandas as pd
m = u.spec_from_file_location("a", "examples/rv/app_value-v1.py"); a = u.module_from_spec(m)
with contextlib.redirect_stdout(io.StringIO()): m.loader.exec_module(a)
D, ST, st, al, W = a.D, a.ST, a.st, a.al, a.W; hw = sum(W[(t, .10, h)][0] for t in "PC" for h in (10, 11)) / 100 * .18; sh = lambda x: x.mean() / x.std() * 252 ** .5
def book(gex=True, hmm=True, rich=True, keep=al):
    """signal off = its orders go out every day; keep = extra filter on every condor sold"""
    late, two, gx = (ST.hmm == 1) if hmm else al, (ST.hmm == 0) if hmm else al, (ST.gex >= 1) if gex else al; lo, hi = ((ST.rich == 0), (ST.rich == 2)) if rich else (al, al); cap = pd.Series(np.where(late & lo, .75, 1.), D)
    L = [a.day((14, 15), late & keep, cap), a.day((11, 12, 13), lo & keep, cap), a.multi(2, two & gx & keep, 1), a.multi(14, gx & keep, 2)]; return sum(x for x, _ in L) + hw.where(hi, 0), sum(n for _, n in L) + int(sum(((W[("P", .10, h)][1] > 0) & hi).sum() for h in (10, 11)))
N = dict(letf="Leveraged ETFs", skew="Skew", illiq="Illiquidity", pens="Month-end", slope="Short slope", level="IV level", dix="DIX", vc="Vol-control flow", cta="CTA flow")
base, n0 = book(); R = {"Combo": dict(trades=n0, **st(base))}; X = {"Combo": base}
for c, nm in dict(gex="GEX", hmm="HMM regime", rich="IV / realized").items(): x, n = book(**{c: False}); R["- " + nm] = dict(trades=n, **st(x)); X["- " + nm] = x
mon = D.to_series().groupby(D.to_period("M")); fixed = {}
for c, nm in N.items():
    zs = sorted(ST[c].dropna().unique()); K = {None: al, **{z: ST[c] != z for z in zs}}; B = {z: book(keep=k)[0] for z, k in K.items()}; fixed[nm] = {z: round(sh(B[z]) - sh(base), 2) for z in zs}; keep = al.copy(); pick = []
    for p, ix in mon:
        i = D.get_loc(ix.iloc[0]); z = None if i < 250 else max(K, key=lambda q: sh(B[q].iloc[:i])); keep[ix] = K[z][ix]; pick.append(z)
    x, n = book(keep=keep); R["+ " + nm] = dict(trades=n, **st(x)); X["+ " + nm] = x; print(nm, "elecciones", pd.Series(pick).value_counts(dropna=False).to_dict())
T = pd.DataFrame(R).T; T["dSharpe"] = T.sharpe - T.sharpe["Combo"]; g = np.random.default_rng(0); n = len(D); Z = pd.DataFrame(X).to_numpy(); b = []
for _ in range(4000): i = (g.integers(0, n, n // 21 + 1)[:, None] + np.arange(21)).ravel()[:n] % n; s = Z[i].mean(0) / Z[i].std(0) * 252 ** .5; b.append(s - s[0])
T[["lo", "hi"]] = np.percentile(b, [2.5, 97.5], axis=0).T; print(T.round(2).to_string()); print("filtro fijo, elegido mirando todo el periodo", fixed); pickle.dump(T, open(a.o / "ablation.pkl", "wb"))
