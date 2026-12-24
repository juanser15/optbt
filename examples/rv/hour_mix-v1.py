"""One entry hour against several, same total risk. 0DTE 15/5 condors held to the close. Same arguments as filter_study-v1.py."""
import importlib.util as u, sys
import numpy as np, pandas as pd
m = u.spec_from_file_location("f", "examples/rv/filter_study-v1.py"); f = u.module_from_spec(m); m.loader.exec_module(f)
pd.set_option("display.width", 220); D, ST, G, o = f.D, f.ST, f.G, f.o; H = list(range(10, 16)); R = pd.DataFrame({h: G[("condor", f"{h}:00", 0)].r.reindex(D) for h in H})
def line(x):
    y = x.fillna(0) / 100; e = 1 + (y / 100).cumsum(); k = x.dropna(); return dict(dias=len(k), media=k.mean(), sharpe=y.mean() / y.std() * 252 ** .5, gana=(k > 0).mean() * 100, p5=k.quantile(.05), es5=k[k <= k.quantile(.05)].mean(), perdida_total=(k <= -95).mean() * 100, dd=((e - e.cummax()).min()) * 100)
S = {"todos": pd.Series(True, D), "IVRV bajo": ST.rich == 0, "HMM off": ST.hmm == 1, "GEX alto": ST.gex == 2}
for n, q in S.items():
    X = R[q]; T = {f"solo {h}": line(R[h].where(q)) for h in H}
    for nm, L in (("11+12+13", [11, 12, 13]), ("13+14+15", [13, 14, 15]), ("12+14", [12, 14]), ("14+15", [14, 15]), ("11 a 15", [11, 12, 13, 14, 15]), ("10 a 15", H)): T[nm] = line(R[L].mean(axis=1).where(q))
    print("\n==", n); print(pd.DataFrame(T).T.round(2).to_string()); print("correlacion entre horas"); C = X.corr(); print(C.round(2).to_string()); e = np.linalg.eigvalsh(C)[::-1]; print("autovalores %", (100 * e / e.sum()).round(0), "apuestas efectivas", round(e.sum() ** 2 / (e ** 2).sum(), 1))
B = R < -50; print("\ndias con perdida grande (<-50% del riesgo) por hora %", (100 * B.mean()).round(1).to_dict()); n = B.sum(axis=1); print("si al menos una hora pierde grande, cuantas pierden", n[n > 0].value_counts().sort_index().to_dict()); print("P(pierde grande col | perdio fila)"); print(pd.DataFrame({b: {a: 100 * (B[a] & B[b]).sum() / B[a].sum() for a in H} for b in H}).round(0).to_string())
P = pd.read_parquet(o / "path.parquet"); P.columns = [int(c) for c in P.columns]; hr = np.log(P).diff(axis=1).iloc[:, 1:]; sc = hr.abs().rolling(60, min_periods=20).median().shift(); z = hr.abs() / sc; w = z.idxmax(axis=1, skipna=True).where(z.max(axis=1) > 4); print("\nshock = la hora con movimiento > 4 veces lo normal de esa hora"); print("dias", w.value_counts().sort_index().to_dict()); print("resultado medio por hora de entrada (col) segun la hora en que termina el shock (fila)"); print(R.groupby(w).mean().round(0).to_string()); print("sin shock", R[w.isna()].mean().round(1).to_dict(), int(w.isna().sum()))
