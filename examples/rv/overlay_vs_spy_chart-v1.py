"""One image: buy-and-hold SPY, the 25% SPY regime portfolio, and the same with the 3% condors. Usage: python overlay_vs_spy_chart-v1.py overlay.pkl OUT.png"""
import pickle, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.dates as md, matplotlib.pyplot as plt, pandas as pd
D = pickle.load(open(sys.argv[1], "rb")); R, S = D["R"], D["st"]
plt.rcParams.update({"font.family": ["Liberation Sans", "DejaVu Sans"], "font.size": 11})
INK, MUT, GRID = "#16202e", "#6b7480", "#e6e9ed"
L = [("Portafolio + condors", "Tu señal + condors 3%", "#12355b", 2.8), ("SPY", "SPY pasivo", "#c8792b", 2.0), ("Portafolio sin condors", "Tu señal sola", "#9aa3ad", 2.0)]
f = plt.figure(figsize=(8.4, 7.6), facecolor="white"); a = f.add_axes([.085, .37, .68, .49])
f.text(.045, .945, "SPY pasivo contra tu señal, sola y con condors", size=17, weight="bold", color=INK)
f.text(.045, .908, "Crecimiento de $100, enero 2023 a 4 de diciembre 2026, dividendos incluidos", color=MUT)
Y = []
for k, n, c, w in L:
    e = 100 * (1 + R[k]).cumprod(); q = e.resample("W-FRI").last().dropna(); q.index = q.index.where(q.index <= e.index[-1], e.index[-1]); q = pd.concat([pd.Series([100.0], [e.index[0] - pd.Timedelta(days=1)]), q])
    a.plot(q, color=c, lw=w, solid_capstyle="round", zorder=3 if w > 2.5 else 2); a.plot(q.index[-1], q.iloc[-1], "o", ms=6, color=c, clip_on=False, zorder=4); Y.append([q.iloc[-1], n, w, q.index[-1]])
for i, (v, n, w, x) in enumerate(Y):
    p = v + (4 if i == 0 else -5 if i == 1 else 0)
    a.annotate(f"{n}\n${v:.0f}", (x, p), xytext=(10, 0), textcoords="offset points", va="center", color=INK, weight="bold" if i == 0 else "normal", size=10.5, annotation_clip=False)
a.grid(axis="y", color=GRID); a.set_axisbelow(True); a.tick_params(length=0, colors=MUT); [s.set_visible(False) for s in a.spines.values()]
a.xaxis.set_major_locator(md.YearLocator()); a.xaxis.set_major_formatter(md.DateFormatter("%Y")); a.yaxis.set_major_formatter(lambda v, _: f"${v:.0f}"); a.set_xlim(right=pd.Timestamp("2027-01-05"))
t = f.add_axes([.045, .075, .91, .235]); t.axis("off"); t.set_xlim(0, 1); t.set_ylim(0, 4)
X = [.47, .60, .73, .87, 1.0]
for x, h in zip(X, ["CAGR", "Sharpe", "Vol", "Max DD", "Trades"]): t.text(x, 3.4, h, ha="right", color=MUT)
for i, (k, n, c, w) in enumerate(L):
    s, y = S[k], 2.4 - i; t.plot([0, 1], [y + .68] * 2, color=GRID, lw=.9); t.text(0, y, n, color=INK, weight="bold" if i == 0 else "normal")
    for x, v in zip(X, [f"{s['cagr']:.1%}", f"{s['sharpe']:.2f}", f"{s['vol']:.1%}", f"{s['dd']:.1%}", str(D["n"]) if i == 0 else "–"]): t.text(x, y, v.replace("-", "−"), ha="right", color=INK, weight="bold" if i == 0 else "normal")
f.text(.045, .022, "Tu señal: 25% SPY y 75% IEF en risk-on; 100% IEF en risk-off. Condors a mid, con 3% de la cuenta en riesgo por día.", color=MUT, size=9.3)
f.savefig(sys.argv[2], dpi=170)
