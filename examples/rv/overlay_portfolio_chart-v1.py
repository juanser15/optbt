"""One page: portfolio with and without the condor overlay against VBINX. Usage: python overlay_portfolio_chart-v1.py overlay.pkl OUT(.pdf/.png added)"""
import pickle
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as md
import matplotlib.pyplot as plt
import pandas as pd

D = pickle.load(open(sys.argv[1], "rb")); R, S = D["R"], D["st"]
plt.rcParams.update({"font.family": ["Liberation Sans", "DejaVu Sans"], "font.size": 10, "pdf.fonttype": 42})
INK, MUT, GRID = "#16202e", "#6b7480", "#e6e9ed"
L = [("Portafolio + condors", "#12355b", 2.6), ("VBINX (60/40)", "#c8792b", 1.7), ("Portafolio sin condors", "#9aa3ad", 1.7)]
f = plt.figure(figsize=(8.27, 9.6), facecolor="white")
f.text(.08, .962, "Portafolio SPY + Treasuries con overlay de condors al 3%", size=15.5, weight="bold", color=INK)
f.text(.08, .940, "Crecimiento de $100, enero 2023 a 4 de diciembre 2026. Dividendos incluidos, opciones a mid.", color=MUT)
a = f.add_axes([.08, .55, .70, .365]); b = f.add_axes([.08, .385, .70, .115], sharex=a)
for k, c, w in L:
    e = 100 * (1 + R[k]).cumprod(); wk = e.resample("W-FRI").last().dropna(); wk.index = wk.index.where(wk.index <= e.index[-1], e.index[-1])
    wk = pd.concat([pd.Series([100.0], [e.index[0] - pd.Timedelta(days=1)]), wk])
    a.plot(wk, color=c, lw=w, solid_capstyle="round", zorder=3 if w > 2 else 2)
    a.annotate(f"{k}\n${wk.iloc[-1]:.0f}", (wk.index[-1], wk.iloc[-1]), xytext=(8, 0), textcoords="offset points", va="center", color=INK if w > 2 else MUT, weight="bold" if w > 2 else "normal", size=9.5, annotation_clip=False)
    a.plot(wk.index[-1], wk.iloc[-1], "o", ms=5, color=c, clip_on=False, zorder=4)
    if k != "Portafolio sin condors":
        dd = 100 * (e / e.cummax().clip(lower=100) - 1)
        if w > 2: b.fill_between(dd.index, dd, 0, color=c, alpha=.22, lw=0)
        b.plot(dd, color=c, lw=1.1)
b.set_title("Caída desde el máximo (%)", loc="left", size=10, color=INK, weight="bold", pad=6)
for x in (a, b):
    x.grid(axis="y", color=GRID, lw=.8); x.set_axisbelow(True); x.tick_params(length=0, colors=MUT)
    for s in x.spines.values(): s.set_visible(False)
a.xaxis.set_major_locator(md.YearLocator()); a.xaxis.set_major_formatter(md.DateFormatter("%Y")); a.tick_params(labelbottom=False)
a.yaxis.set_major_formatter(lambda v, _: f"${v:.0f}"); b.set_yticks([0, -5, -10])
t = f.add_axes([.08, .10, .86, .235]); t.axis("off"); t.set_xlim(0, 1); t.set_ylim(0, 7)
H = ["CAGR", "Sharpe", "Vol", "Max DD", "Peor día", "Trades"]; X = [.44, .55, .66, .77, .88, 1.0]
for x, h in zip(X, H): t.text(x, 6.45, h, ha="right", color=MUT, size=9.5)
rows = [k for k, *_ in L] + ["SPY", "Condors 3% solos"]
for i, k in enumerate(rows):
    s, y = S[k], 5.35 - i * 1.05; W = "bold" if i == 0 else "normal"
    t.plot([0, 1], [y + .68] * 2, color=GRID, lw=.8)
    t.text(0, y, k, weight=W, color=INK)
    for x, v in zip(X, [f"{s['cagr']:.1%}", f"{s['sharpe']:.2f}", f"{s['vol']:.1%}", f"{s['dd']:.1%}", f"{s['peor']:.1%}", str(D["n"]) if "ondors" in k and "sin" not in k else "–"]): t.text(x, y, v.replace("-", "−"), ha="right", weight=W, color=INK)
f.text(.08, .035, "Base: risk-on 25% SPY y 75% IEF (Treasuries 7–10 años); risk-off 0% SPY y 100% IEF. Se opera en la apertura siguiente a la señal.\n"
       "Condors: regla de régimen y GEX, 3% de riesgo por trade, con el portafolio como margen.\nSharpe sobre letras (BIL); el de condors solos no descuenta tasa. Backtest: la regla se eligió con datos hasta septiembre 2026.", color=MUT, size=8.3, linespacing=1.5)
for x in ("pdf", "png"): f.savefig(f"{sys.argv[2]}.{x}", dpi=170)
