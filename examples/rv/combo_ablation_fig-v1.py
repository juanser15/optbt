"""Bars: Sharpe of the Combo without each used signal, and with each unused one added. Args: RUNS_DIR OUT_DIR"""
import glob, pickle, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.font_manager as fm, matplotlib.pyplot as plt
T = pickle.load(open(f"{sys.argv[1]}/ablation.pkl", "rb")).sharpe; [fm.fontManager.addfont(x) for x in glob.glob("/usr/share/**/texgyreheros-*.otf", recursive=True)]
NAVY, ORG, GRY, INK, MUT = "#12355b", "#c8792b", "#b4bcc6", "#16202e", "#5d6773"; plt.rcParams.update({"font.family": "TeX Gyre Heros", "font.size": 9, "pdf.fonttype": 42})
A, B = [T[T.index.str.startswith(s)].sort_values(ascending=s == "- ") for s in ("- ", "+ ")]; f, a = plt.subplots(figsize=(7.1, 3.35)); y = 0; tk = []
def head(t): global y; a.text(-.02, y, t, weight="bold", size=9.6, color=INK, ha="right", va="center"); y -= 1
def bar(n, v, c, w="normal"): global y; a.barh(y, v, color=c, height=.7, zorder=2); a.text(-.02, y, n, ha="right", va="center", color=INK, weight=w); a.text(v + .03, y, f"{v:.2f}", va="center", color=INK, weight=w, size=8.8, zorder=5, bbox=dict(fc="white", ec="none", pad=.6)); y -= 1
bar("Combo as it is", T["Combo"], NAVY, "bold"); y -= .35; head("Take one out")
for k, v in A.items(): bar("No " + k[2:], v, ORG)
y -= .35; head("Add one more")
for k, v in B.items(): bar(k, v, GRY)
a.axvline(T["Combo"], color=NAVY, lw=1, ls=(0, (3, 2)), zorder=3); a.set_xlim(0, 3.5); a.set_ylim(y + .4, .6); a.set_xticks([]); a.set_yticks([]); [s.set_visible(False) for s in a.spines.values()]; f.subplots_adjust(left=.2, right=.99, top=.995, bottom=.005); f.savefig(f"{sys.argv[2]}/f2.pdf")
