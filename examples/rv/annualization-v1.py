"""How the numbers are annualized, against the usual alternatives. Args: FULL_RUNS RUNS_DIR"""
import glob, sys
import numpy as np, pandas as pd
R, T = [], []
for f in glob.glob(f"{sys.argv[1]}/combo-*/daily.parquet"): R.append(pd.read_parquet(f).ret); T.append(pd.read_parquet(f.replace("daily", "trades")).assign(leg=f.split("/")[-2]))
x = pd.concat(R, axis=1).fillna(0).sum(axis=1); T = pd.concat(T); n = len(x); a = lambda y, k: (100 * y.std() * k ** .5, y.mean() / y.std() * k ** .5)
print("dias", n, x.index[0].date(), x.index[-1].date(), "dias en cero", int((x == 0).sum()), "trades", len(T)); print("diario x raiz 252: vol, sharpe", a(x, 252))
z = x[x != 0]; print("solo dias con resultado, x252", a(z, 252), "| con su frecuencia real", len(z) / n * 252, a(z, len(z) / n * 252))
for nm, q, k in (("semanal", "W-FRI", 52), ("mensual", "ME", 12)): w = (1 + x).resample(q).prod() - 1; print(nm, len(w), a(w, k))
for g in (5, 21): w = pd.Series(np.add.reduceat(x.to_numpy(), np.arange(0, n - n % g, g))); print(f"bloques de {g} dias", a(w, 252 / g))
k = 5; s0 = x.var() * n; s = s0 + 2 * sum((1 - l / (k + 1)) * ((x - x.mean()) * (x - x.mean()).shift(l)).sum() for l in range(1, k + 1)); print("autocorr 1..5", [round(x.autocorr(l), 3) for l in range(1, 6)], "vol newey-west", 100 * (s / n * 252) ** .5, "sharpe", x.mean() * 252 / (s / n * 252) ** .5, "error autocorr", round(1.96 / n ** .5, 3))
t = T.ret; f = len(T) / n * 252; print("por trade (mal): trades/año", f, "vol, sharpe", a(t, f)); d = T[T.dte == 0].groupby("entry").ret.agg(["sum", "count"]); print("trades 0DTE por dia activo", d["count"].mean())
print("se x sharpe", ((1 + .5 * (x.mean() / x.std()) ** 2) / n * 252) ** .5)
S = pd.read_parquet(f"{sys.argv[2]}/shock.parquet") if len(sys.argv) > 2 else None
