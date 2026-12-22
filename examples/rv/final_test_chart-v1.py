"""Chart of the final test. Usage: python final_test_chart-v1.py FINAL.pkl OUT.png"""
import pickle
import sys

import matplotlib; matplotlib.use("Agg")
import matplotlib.dates as md
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans"], "font.size": 9, "text.color": "#1b2430", "xtick.color": "#6b7684", "ytick.color": "#6b7684"})
R = pickle.load(open(sys.argv[1], "rb"))["hora"]; es = lambda v, d=1: f"{v:.{d}f}".replace(".", ",").replace("-", "−") + "%"
f, ax = plt.subplots(3, 1, figsize=(5.4, 8.6), dpi=200, gridspec_kw=dict(height_ratios=[1, 1, .85])); f.subplots_adjust(left=.1, right=.77, top=.86, bottom=.05, hspace=.5)
f.text(.1, .965, "Prueba final: datos que nunca miramos", size=13, weight="bold"); f.text(.1, .945, "4 de septiembre a 4 de diciembre de 2026, 64 ruedas. Entrada 14h NY, a mid.", size=8.5, color="#6b7684")
C = {"Combinación": ("#1f5fa8", 2.3), "0DTE siempre": ("#1b2430", 1.4), "2 días siempre": ("#a7afb9", 1.4)}
for a in ax:
    for s in a.spines.values(): s.set_visible(False)
    a.tick_params(length=0); a.grid(axis="y", color="#eef1f4"); a.set_axisbelow(True); a.axhline(0, color="#aab2bc", lw=.8)
for a, w in zip(ax, (1, 3)):
    for k, s in R["S"].items():
        e = ((1 + w * s).cumprod() - 1) * 100; a.plot(e.index, e, color=C[k][0], lw=C[k][1], solid_joinstyle="round"); a.annotate(f"{k}\n{es(e.iloc[-1])}", (1.02, e.iloc[-1]), xycoords=("axes fraction", "data"), size=8.3, va="center", color=C[k][0], weight="bold" if k == "Combinación" else "normal", annotation_clip=False)
    a.set_title(f"{w}% de la cuenta por trade", loc="left", size=9.8, weight="bold", pad=8); a.yaxis.set_major_formatter(FuncFormatter(lambda v, _: es(v, 0))); a.xaxis.set_major_locator(md.MonthLocator()); a.xaxis.set_major_formatter(FuncFormatter(lambda v, _: "ene feb mar abr may jun jul ago sep oct nov dic".split()[md.num2date(v).month - 1])); a.margins(x=.01)
g = lambda k, m: 100 * R["T"][k][m(R["T"][k])].ret.sum()
off, lo, hi = (lambda t: t.off.astype(bool)), (lambda t: ~t.off.astype(bool) & (t.q < 1 / 3)), (lambda t: ~t.off.astype(bool) & (t.q >= 1 / 3))
L = [("Risk-off", off), ("Risk-on,\nGEX bajo", lo), ("Risk-on, GEX\nmedio o alto", hi)]; a = ax[2]
for i, (n, m) in enumerate(L):
    for d, k, c in ((-.2, "0", "#1b2430"), (.2, "2", "#a7afb9")):
        v = g(k, m); a.bar(i + d, v, .37, color=c, label={"0": "0DTE", "2": "2 días"}[k] if i == 0 else None); a.annotate(es(v, 2), (i + d, v), xytext=(0, 3 if v > 0 else -3), textcoords="offset points", ha="center", va="bottom" if v > 0 else "top", size=8)
a.set_xticks(range(3), [n for n, _ in L]); a.set_yticks([]); a.margins(y=.2); a.legend(frameon=False, loc="upper left", bbox_to_anchor=(1, 1), fontsize=8.5); a.set_title("De dónde salió, con 1% por trade", loc="left", size=9.8, weight="bold", pad=8)
f.savefig(sys.argv[2])
