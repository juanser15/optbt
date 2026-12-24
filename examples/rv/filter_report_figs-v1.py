"""Figures of the conditions report. Usage: python filter_report_figs-v1.py RUNS_DIR OUT"""
import glob, pickle, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.dates as md, matplotlib.font_manager as fm, matplotlib.pyplot as plt, numpy as np, pandas as pd
from matplotlib.colors import LinearSegmentedColormap
B, O = sys.argv[1:3]; c = pickle.load(open(f"{B}/combo.pkl", "rb")); w = pickle.load(open(f"{B}/wf.pkl", "rb")); P = pickle.load(open(f"{B}/books.pkl", "rb"))
[fm.fontManager.addfont(x) for x in glob.glob("/usr/share/**/texgyreheros-*.otf", recursive=True)]
NAVY, ORG, GRY, INK, MUT, GRID = "#12355b", "#c8792b", "#b4bcc6", "#16202e", "#5d6773", "#e6e9ed"
plt.rcParams.update({"font.family": "TeX Gyre Heros", "font.size": 8.4, "pdf.fonttype": 42})
es = lambda v, n=1, s="": f"{round(v, n) + 0.0:.{n}f}{s}".replace(".", ",").replace("-", "−")
def clean(a, ax="y"): a.grid(axis=ax, color=GRID, lw=.7); a.set_axisbelow(True); a.tick_params(length=0, colors=MUT); [s.set_visible(False) for s in a.spines.values()]
NM = dict(gex="GEX (MGEX v1)", slope="Pendiente corta (IV 7d / 30d)", skew="Skew (risk reversal 25 delta)", level="Nivel de IV", rich="IV contra vol realizada", letf="Rebalanceo de LETF", dix="DIX", illiq="Iliquidez", hmm="HMM", vc="Flujo vol-control", cta="Flujo CTA", pens="Fin de mes", move="Movimiento de la mañana", price="Straddle contra su historia", todas="Todas juntas")
# 1. move against price
X = c["X"].astype({"mov 11": float, "precio 11": float}); y = 100 * X.loc[["gex", "level", "slope", "skew", "hmm", "rich", "illiq", "dix", "pens"], ["mov 11", "precio 11"]]; y = y.iloc[::-1]
LB = dict(gex="GEX: bajo contra alto", level="Nivel de IV: alto contra bajo", slope="Pendiente corta: alta contra baja", skew="Skew: empinado contra plano", hmm="HMM: risk-off contra risk-on", rich="IV / realizada: cara contra barata", illiq="Iliquidez: alta contra baja", dix="DIX: alto contra bajo", pens="Fin de mes contra el resto")
y.loc["gex"] = 100 * (1 / (1 + y.loc["gex"] / 100) - 1)
f, a = plt.subplots(figsize=(7.1, 2.9)); clean(a, "x"); q = np.arange(len(y))
a.hlines(q, y["precio 11"], y["mov 11"], color=GRY, lw=2.2, zorder=2); a.plot(y["mov 11"], q, "o", color=NAVY, ms=7.5, zorder=4, label="Lo que se movió el SPX"); a.plot(y["precio 11"], q, "o", color="white", mec=ORG, mew=1.8, ms=7, zorder=3, label="Lo que cobraba el straddle ATM")
a.set_yticks(q, [LB[k] for k in y.index]); a.tick_params(axis="y", colors=INK); a.axvline(0, color=MUT, lw=.8); a.xaxis.set_major_formatter(lambda v, _: es(v, 0, "%")); a.set_xlim(-10, 88); a.legend(loc="lower right", frameon=False, fontsize=8); f.tight_layout(pad=.3); f.savefig(f"{O}/f1.pdf")
# 2. GEX by tenor
Q = c["Q"]; ks = [0, 1, 2, 3, 7, 14, 30]; f, A = plt.subplots(1, 2, figsize=(7.1, 2.45), sharey=False)
for a, s, t in zip(A, ("condor", "fly"), ("Condor 15/5 delta", "Iron fly 50/5 delta")):
    clean(a)
    for i, (r, col) in enumerate((("GEX bajo", ORG), ("sin GEX bajo", NAVY))):
        v = [float(Q.loc[(s, k, r), "r"]) for k in ks]; x = np.arange(7) + (i - .5) * .38; a.bar(x, v, .36, color=col, label=("GEX bajo", "GEX medio o alto")[i], zorder=3)
        for xx, vv in zip(x, v): a.text(xx, vv + (.18 if vv >= 0 else -.18), es(vv), ha="center", va="bottom" if vv >= 0 else "top", fontsize=7, color=INK)
    a.axhline(0, color=MUT, lw=.8); a.set_xticks(range(7), ["0DTE"] + [f"{k}d" for k in ks[1:]]); a.set_title(t, loc="left", size=8.8, weight="bold", color=INK); a.set_yticks([]); a.grid(False); a.margins(y=.12)
A[0].legend(frameon=False, fontsize=7.8, loc="lower left"); f.tight_layout(pad=.4, w_pad=1.5); f.savefig(f"{O}/f2.pdf")
# 3. walk-forward heat map
S = w["R"].pivot(index="f", columns="j", values="sharpe"); d = S.sub(S.loc["siempre"]).drop("siempre"); J = [("condor", f"{h}:00", 0) for h in (11, 13, 14, 15)] + [("condor", "14:00", k) for k in (1, 2, 3, 7, 14, 30)]; d = d[J]
o = ["gex", "letf", "illiq", "hmm", "skew", "slope", "level", "rich", "price", "move", "pens", "vc", "cta", "dix", "todas"]; d = d.loc[o]; print(d.round(2).to_string())
f, a = plt.subplots(figsize=(7.1, 3.35)); C = LinearSegmentedColormap.from_list("d", [ORG, "#f4f4f2", NAVY]); C.set_bad("white"); Z = np.ma.masked_invalid(d.to_numpy(float)); a.imshow(Z, cmap=C, vmin=-.8, vmax=.8, aspect="auto")
for (i, k), v in np.ndenumerate(d.to_numpy(float)):
    if v == v: a.text(k, i, ("+" if round(v, 2) > 0 else "") + es(v, 2), ha="center", va="center", fontsize=7.6, color="white" if abs(v) > .48 else INK)
a.set_xticks(range(10), ["0DTE\n11 h", "0DTE\n13 h", "0DTE\n14 h", "0DTE\n15 h"] + [f"{k} d\n14 h" for k in (1, 2, 3, 7, 14, 30)]); a.xaxis.tick_top(); a.set_yticks(range(len(o)), [NM[k] for k in o]); a.tick_params(length=0, colors=INK); [s.set_visible(False) for s in a.spines.values()]
a.set_xticks(np.arange(-.5, 10), minor=True); a.set_yticks(np.arange(-.5, len(o)), minor=True); a.grid(which="minor", color="white", lw=2); a.tick_params(which="minor", length=0, top=False); f.tight_layout(pad=.3); f.savefig(f"{O}/f3.pdf")
# 4. Combo with one more filter
K = c["C"].set_index("f"); b = K.sharpe.Combo; k = K.drop("Combo").sharpe.sort_values(); f, a = plt.subplots(figsize=(3.45, 2.75)); a.barh([NM[i] for i in k.index], k, color=[NAVY if v > b else GRY for v in k], height=.68, zorder=3); a.axvline(b, color=ORG, lw=1.4, zorder=4)
for i, v in enumerate(k): a.text(.04, i, es(v, 2), va="center", fontsize=7.2, color="white" if v > b else INK, zorder=5)
clean(a, "x"); a.grid(False); a.set_xticks([]); a.tick_params(axis="y", colors=INK, labelsize=7.6); a.text(b + .06, -1.25, f"Combo sin filtro extra: {es(b, 2)}", color=ORG, ha="right", fontsize=7.8, weight="bold"); a.set_ylim(-1.6, len(k) - .4); f.tight_layout(pad=.3); f.savefig(f"{O}/f4.pdf")
# 5. Combo plus 14 days
f, a = plt.subplots(figsize=(3.45, 2.75)); clean(a); L = [("+14d x2", "Combo +\n14 días", NAVY, 2), ("Combo", "Combo", ORG, 1.5), ("solo 14d x2", "14 días solo", GRY, 1.5)]
for kk, n, col, lw in L:
    e = 100 * (1 + P[kk][0]).cumprod(); e = e.resample("W-FRI").last(); a.plot(e, color=col, lw=lw); a.annotate(f"{n}\n${e.iloc[-1]:.0f}", (e.index[-1], e.iloc[-1]), xytext=(4, 0), textcoords="offset points", va="center", fontsize=7.4, color=INK)
a.xaxis.set_major_locator(md.YearLocator()); a.xaxis.set_major_formatter(md.DateFormatter("%Y")); a.yaxis.set_major_formatter(lambda v, _: f"${v:.0f}"); a.set_xlim(right=pd.Timestamp("2027-10-20")); a.set_xticks([pd.Timestamp(f"{y}-01-01") for y in range(2023, 2027)]); f.tight_layout(pad=.3); f.savefig(f"{O}/f5.pdf")
