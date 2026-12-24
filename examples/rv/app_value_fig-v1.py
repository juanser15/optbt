"""Bars: what each Meridium app adds. Args: RUNS_DIR OUT_DIR..."""
import glob, pickle, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.font_manager as fm, matplotlib.pyplot as plt
R = pickle.load(open(f"{sys.argv[1]}/appvalue.pkl", "rb"))["R"]; [fm.fontManager.addfont(x) for x in glob.glob("/usr/share/**/texgyreheros-*.otf", recursive=True)]
plt.rcParams.update({"font.family": "TeX Gyre Heros", "font.size": 9, "pdf.fonttype": 42}); C = ["#b4bcc6", "#b4bcc6", "#b4bcc6", "#12355b"]; N = ["No signals", "Regimecast only", "Flowcast only", "Both"]; f, Z = plt.subplots(1, 3, figsize=(7.1, 1.5), sharey=True)
for a, (k, t) in zip(Z, (("sharpe", "Sharpe"), ("sortino", "Sortino"), ("dd", "Max drawdown"))):
    v = [abs(R[x][k]) for x in ("none", "regimecast", "flowcast", "both")]; a.barh(range(4)[::-1], v, color=C, height=.68); a.set_title(t, loc="left", weight="bold", size=9.6, color="#16202e"); a.set_xticks([]); a.set_xlim(0, max(v) * 1.24); a.tick_params(length=0, colors="#16202e"); [s.set_visible(False) for s in a.spines.values()]
    for i, x in enumerate(v): a.text(x + max(v) * .02, 3 - i, f"−{x:.1f}%" if k == "dd" else f"{x:.2f}", va="center", size=8.8, color="#16202e")
Z[0].set_yticks(range(4)[::-1], N); f.tight_layout(pad=.3, w_pad=1.6); [f.savefig(f"{o}/fa.pdf") for o in sys.argv[2:]]
