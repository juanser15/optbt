"""Figures of the English signals report, v4. APP_RUNS = runs of the first Combo, NEW_RUNS = runs of the Combo with every option on. Usage: python signals_report_figs-v4.py RUNS_DIR APP_RUNS NEW_RUNS MARKET OUT"""
import glob, pickle, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.dates as md, matplotlib.font_manager as fm, matplotlib.pyplot as plt, numpy as np, pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from optbt.structures import portfolio as PF
from optbt.structures.market import MarketData
B, A, A2, MK, O = sys.argv[1:6]; L = lambda n: pickle.load(open(f"{B}/{n}.pkl", "rb")); c, val, gr = L("combo"), L("value"), L("grid")
[fm.fontManager.addfont(x) for x in glob.glob("/usr/share/**/texgyreheros-*.otf", recursive=True)]
NAVY, ORG, GRY, INK, MUT, GRID = "#12355b", "#c8792b", "#b4bcc6", "#16202e", "#5d6773", "#e6e9ed"
plt.rcParams.update({"font.family": "TeX Gyre Heros", "font.size": 9, "pdf.fonttype": 42}); mi = lambda s: s.replace("-", "−")
def clean(a, ax="y"): a.grid(axis=ax, color=GRID, lw=.7); a.set_axisbelow(True); a.tick_params(length=0, colors=MUT); [s.set_visible(False) for s in a.spines.values()]
# 1 move against price
X = c["X"].astype({"mov 11": float, "precio 11": float}); LB = dict(gex="GEX: low vs high", level="IV level: high vs low", slope="Short slope: steep vs flat", skew="Skew: steep vs flat", rich="IV / realized: rich vs cheap"); y = 100 * X.loc[list(LB), ["mov 11", "precio 11"]].iloc[::-1]; y.loc["gex"] = 100 * (1 / (1 + y.loc["gex"] / 100) - 1)
f, a = plt.subplots(figsize=(7.1, 2.2)); clean(a, "x"); q = np.arange(len(y)); a.hlines(q, y["precio 11"], y["mov 11"], color=GRY, lw=2.4, zorder=2); a.plot(y["mov 11"], q, "o", color=NAVY, ms=8, zorder=4, label="How much more SPX moved"); a.plot(y["precio 11"], q, "o", color="white", mec=ORG, mew=2, ms=7.5, zorder=3, label="How much more the straddle cost")
a.set_yticks(q, [LB[k] for k in y.index]); a.tick_params(axis="y", colors=INK); a.xaxis.set_major_formatter(lambda v, _: f"+{v:.0f}%" if v else "0%"); a.set_xlim(0, 88); a.set_ylim(-.6, 4.6); f.legend(loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(.6, 1.0)); f.tight_layout(pad=.3, rect=(0, 0, 1, .92)); f.savefig(f"{O}/f1.pdf")
# 2 value added
N = dict(gex="GEX", hmm="HMM regime", slope="Short slope", skew="Skew", level="IV level", rich="IV / realized", letf="Leveraged ETFs", illiq="Illiquidity", dix="DIX", vc="Vol-control flow", cta="CTA flow", pens="Month-end"); f, Z = plt.subplots(1, 2, figsize=(7.1, 3.3))
for a, b, t in zip(Z, ("0DTE", "1-14 days"), ("0DTE condors", "1 to 14-day condors")):
    T = val[b]["T"].sort_values("shapley"); q = np.arange(len(T)); a.barh(q, T.shapley, color=[NAVY if l < .05 and v > 0 else GRY for v, l in zip(T.shapley, T.luck)], height=.7, zorder=3); a.set_yticks(q, [N[k] for k in T.index]); clean(a, "x"); a.tick_params(axis="y", colors=INK); a.axvline(0, color=MUT, lw=.8); a.set_xlim(-.25, .42); a.set_xticks([])
    a.grid(False); a.set_title(t, loc="left", weight="bold", size=10, color=INK)
    for i, v in enumerate(T.shapley): a.text(v + (.012 if v >= 0 else -.012), i, mi(f"{v:+.2f}"), va="center", ha="left" if v >= 0 else "right", size=8.2, color=INK)
f.tight_layout(pad=.4, w_pad=2); f.savefig(f"{O}/f2.pdf")
# 3 GEX cut-off and window
G = gr["cut"].pivot_table(index="win", columns="z", values="sharpe"); f, a = plt.subplots(figsize=(7.1, 1.95)); C = LinearSegmentedColormap.from_list("b", ["#f2f4f7", NAVY]); a.imshow(G, cmap=C, vmin=.3, vmax=1.3, aspect="auto")
for (i, j), v in np.ndenumerate(G.to_numpy()): a.text(j, i, f"{v:.2f}", ha="center", va="center", size=9, color="white" if v > .8 else INK)
a.set_xticks(range(7), ["No filter", "10%", "20%", "33%", "40%", "50%", "67%"]); a.set_yticks(range(5), ["3 months", "6 months", "1 year", "2 years", "3 years"]); a.tick_params(length=0, colors=INK); [s.set_visible(False) for s in a.spines.values()]; a.set_xticks(np.arange(-.5, 7), minor=True); a.set_yticks(np.arange(-.5, 5), minor=True); a.grid(which="minor", color="white", lw=2); a.tick_params(which="minor", length=0)
a.add_patch(plt.Rectangle((2.5, 1.5), 1, 1, fill=False, ec=ORG, lw=2.4, zorder=5)); a.set_xlabel("Skip the trade when GEX is below this percentile", color=MUT); a.set_ylabel("Compared with the last", color=MUT); f.tight_layout(pad=.3); f.savefig(f"{O}/f3.pdf")
# 4 deltas with and without the filter
Q = gr["grid"]; Q = Q[Q.j.map(lambda j: j[0] == "delta")].copy(); Q["k"] = Q.j.map(lambda j: j[1]); Q["s"] = Q.j.map(lambda j: f"{100 * float(j[2]):.0f}/{100 * float(j[3]):.0f}"); f, Z = plt.subplots(1, 3, figsize=(7.1, 3.1), sharey=True)
for a, k, t in zip(Z, (0, 2, 14), ("0DTE", "2 days", "14 days")):
    P = Q[Q.k == k].pivot(index="s", columns="f", values="sharpe"); o = sorted(P.index, key=lambda s: tuple(map(int, s.split("/"))))[::-1]; P = P.loc[o]
    if k == 0: P.loc["10/8"] = np.nan
    q = np.arange(len(P)); clean(a, "x"); a.hlines(q, P.always, P.gex, color=GRY, lw=1.8); a.plot(P.always, q, "o", color="white", mec=ORG, mew=1.7, ms=5.8, label="Always sell"); a.plot(P.gex, q, "o", color=NAVY, ms=6, label="Skip low GEX"); a.set_title(t, loc="left", weight="bold", size=10, color=INK); a.set_yticks(q, P.index); a.tick_params(axis="y", colors=INK); a.set_xlim(0, 1.7); a.set_xticks([0, .5, 1, 1.5]); print(k, "mejora", (P.gex > P.always).sum(), "hmm en 0DTE" if k == 0 else "combo>gex", ((P.combo > P.always) if k == 0 else (P.combo > P.gex)).sum(), "de", P.gex.notna().sum())
Z[0].set_ylabel("Short / long delta", color=MUT); Z[1].set_xlabel("Sharpe ratio", color=MUT); h, l = Z[0].get_legend_handles_labels(); f.legend(h, l, loc="upper right", ncol=2, frameon=False, bbox_to_anchor=(1, 1.01)); f.tight_layout(pad=.4, rect=(0, 0, 1, .94)); f.savefig(f"{O}/f4.pdf")
# 5 portfolios
S, M = PF.Assets(MK), MarketData(MK); R = [(n, pd.read_parquet(f"{A}/{n}-v1/daily.parquet").ret, pd.read_parquet(f"{A}/{n}-v1/trades.parquet", columns=["entry"])) for n in ("combo-0dte-risk-off", "combo-2-day-risk-on")]
R3 = [(n, pd.read_parquet(f"{A2}/{n}-v1/daily.parquet").ret, pd.read_parquet(f"{A2}/{n}-v1/trades.parquet", columns=["entry"])) for n in ("combo-0dte-risk-off-14h-cap", "combo-0dte-risk-off-15h-cap", "combo-2-day-risk-on", "combo-14-day-gex", "combo-0dte-iv-rv-11h-cap", "combo-0dte-iv-rv-12h-cap", "combo-0dte-iv-rv-13h-cap", "combo-hedge-strangle-10h", "combo-hedge-strangle-11h")]
def pf(w, k, R): return PF.combine(S, M, [(a, r, k, t) for a, r, t in R], dict(risk="SPY", safe="IEF", on=w, off=0, signal="file:regime", op=">", value=.5), ["SPY"], end="2026-12-04")
a3, a2 = pf(.25, 3, R3), pf(.25, 3, R); d = pd.to_datetime(a3["dates"]); f, a = plt.subplots(figsize=(7.1, 2.05)); clean(a); E = {}
for r, n, col, lw, dy in ((a3["rows"][0], "New Combo", NAVY, 2.4, 0), (a2["rows"][0], "First Combo", "#6f9fd0", 1.9, 22), (a3["rows"][3], "Passive SPY", ORG, 1.5, -22)):
    e = pd.Series(100 * (1 + np.array(r["eq"])), d).resample("W-FRI").last().dropna(); a.plot(e, color=col, lw=lw); a.annotate(f"{n}\n${e.iloc[-1]:.0f}", (e.index[-1], e.iloc[-1] + dy), xytext=(6, 0), textcoords="offset points", va="center", size=8.4, color=INK, weight="bold" if col == NAVY else "normal", annotation_clip=False); E[n] = r
a.xaxis.set_major_locator(md.YearLocator()); a.xaxis.set_major_formatter(md.DateFormatter("%Y")); a.yaxis.set_major_formatter(lambda v, _: f"${v:.0f}"); f.tight_layout(pad=.3, rect=(0, 0, .8, 1)); f.savefig(f"{O}/f5.pdf")
for n, r in E.items(): print(n, r["trades"], {k: round(r[k], 4) for k in ("cagr", "sharpe", "vol", "max_dd", "worst")})

# 6 the two ends of IV / realized
f, Z = plt.subplots(1, 2, figsize=(7.1, 1.95)); V = [("0DTE condor sold, % of the amount at risk", (4.0, 0.0, -1.6), NAVY), ("0DTE strangle bought, % of the premium", (-53, -17, 51), ORG)]
for a, (t, y, col) in zip(Z, V):
    b = a.bar(range(3), y, color=[col if v == max(y) else GRY for v in y], width=.62, zorder=3); a.axhline(0, color=MUT, lw=.8); a.set_xticks(range(3), ["Low", "Mid", "High"]); a.tick_params(length=0, colors=INK); a.set_yticks([]); [q.set_visible(False) for q in a.spines.values()]; a.set_title(t, loc="left", weight="bold", size=9.4, color=INK); m = max(map(abs, y)); a.set_ylim(min(y) - .28 * m, max(y) + .28 * m)
    for i, v in enumerate(y): a.text(i, v + (.05 if v >= 0 else -.05) * m, mi(f"{v:+.0f}%" if m > 10 else f"{v:+.1f}%" if v else "0.0%"), ha="center", va="bottom" if v >= 0 else "top", size=9, color=INK)
f.tight_layout(pad=.4, w_pad=3); f.savefig(f"{O}/f6.pdf")
