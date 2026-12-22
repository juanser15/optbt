"""Figures and numbers of the HMM + Combo Signals Condor report. Same arguments as overlay_portfolio-v1.py; writes to OUT (a folder)."""
import importlib.util as u, sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.dates as md, matplotlib.pyplot as plt, numpy as np, pandas as pd
from matplotlib.colors import LinearSegmentedColormap
O = Path(sys.argv[6]); m = u.spec_from_file_location("o", "examples/rv/overlay_portfolio-v1.py"); o = u.module_from_spec(m); m.loader.exec_module(o)
NAVY, ORG, GRY, INK, MUT, GRID = "#12355b", "#c8792b", "#9aa3ad", "#16202e", "#5d6773", "#e6e9ed"
plt.rcParams.update({"font.family": "TeX Gyre Heros", "font.size": 8, "axes.edgecolor": GRID, "pdf.fonttype": 42, "axes.unicode_minus": True})
import glob, matplotlib.font_manager as fm
[fm.fontManager.addfont(f) for f in glob.glob("/usr/share/**/texgyreheros-*.otf", recursive=True)]
es = lambda v, n=1, s="": f"{round(v, n) + 0.0:.{n}f}{s}".replace(".", ",").replace("-", "−")
def clean(a):
    a.grid(axis="y", color=GRID, lw=.7); a.set_axisbelow(True); a.tick_params(length=0, colors=MUT); [s.set_visible(False) for s in a.spines.values()]
def years(a): a.xaxis.set_major_locator(md.YearLocator()); a.xaxis.set_major_formatter(md.DateFormatter("%Y"))
def shade(a):
    g = (o.off != o.off.shift()).cumsum()
    for _, z in o.off.groupby(g):
        if z.iloc[0]: a.axvspan(z.index[0], z.index[-1] + pd.Timedelta(days=1), color=ORG, alpha=.16, lw=0)
H50 = o.base("IEF", w_on=.5) + 5 * o.con
R = {"HMM 50% + Combo 5%": (H50, NAVY, 2.2, 0), "HMM 25% + Combo 3%": (o.R["Portafolio + condors"], "#6f9fd0", 1.9, 11), "SPY pasivo": (o.R["SPY"], ORG, 1.4, -3), "VBINX pasivo": (o.R["VBINX (60/40)"], GRY, 1.4, 2)}
f = plt.figure(figsize=(7.1, 4.15)); a = f.add_axes([.055, .37, .70, .60]); b = f.add_axes([.055, .07, .70, .22], sharex=a)
for i, (k, (r, c, w, dy)) in enumerate(R.items()):
    e = 100 * (1 + r).cumprod(); q = e.resample("W-FRI").last().dropna(); q.index = q.index.where(q.index <= e.index[-1], e.index[-1])
    a.plot(q, color=c, lw=w, zorder=5 - i); a.annotate(f"{k}\n${q.iloc[-1]:.0f}", (q.index[-1], q.iloc[-1] + dy), xytext=(6, 0), textcoords="offset points", va="center", size=7.6, color=INK, weight="bold" if i == 0 else "normal", annotation_clip=False)
    if i < 3: d = 100 * (e / e.cummax().clip(lower=100) - 1); b.plot(d, color=c, lw=.9)
clean(a); clean(b); years(b); a.tick_params(labelbottom=False); a.yaxis.set_major_formatter(lambda v, _: f"${v:.0f}"); b.yaxis.set_major_formatter(lambda v, _: es(v, 0, "%")); b.set_title("Drawdown", loc="left", size=8, color=INK, pad=2); f.savefig(O / "eq.pdf")
raw = pd.read_csv(sys.argv[3], parse_dates=["date"]).set_index("date")["2023":"2026-12-04"]
for nm, s, tl in (("hmm", raw.spread, None), ("gex", 100 * o.gx["2023":"2026-12-04"], 1)):
    f, a = plt.subplots(figsize=(3.45, 1.75)); clean(a); years(a)
    if tl is None: shade(a); a.plot(s, color=NAVY, lw=.9); a.axhline(0, color=MUT, lw=.7); a.set_ylabel("puntos de vol", color=MUT)
    else:
        a.plot(s.rolling(5).mean(), color=NAVY, lw=.9); [a.axhline(y, color=ORG, lw=.9, ls="--") for y in (100 / 3, 200 / 3)]; a.set_ylabel("percentil, 252 ruedas", color=MUT); a.set_ylim(0, 100)
    f.tight_layout(pad=.3); f.savefig(O / f"{nm}.pdf")
CM = LinearSegmentedColormap.from_list("d", [ORG, "#f4f4f2", NAVY])
def heat(a, z, ttl, n=None, vm=12., yl=True):
    M = z.to_numpy(float); c = CM.copy(); c.set_bad("white"); a.imshow(np.ma.masked_invalid(M), cmap=c, vmin=-vm, vmax=vm, aspect="auto")
    for (i, j), v in np.ndenumerate(M):
        if v == v: a.text(j, i, es(v) + (f"\nn = {int(n.to_numpy()[i, j])}" if n is not None else ""), ha="center", va="center", size=7.4 if n is None else 7.2, color="white" if abs(v) > .55 * vm else INK)
    a.set_xticks(range(z.shape[1]), z.columns); a.set_yticks(range(z.shape[0]), z.index if yl else [""] * z.shape[0]); a.tick_params(length=0, labelsize=7.4, colors=INK); [s.set_visible(False) for s in a.spines.values()]
    a.set_xticks(np.arange(-.5, z.shape[1]), minor=True); a.set_yticks(np.arange(-.5, z.shape[0]), minor=True); a.grid(which="minor", color="white", lw=2); a.tick_params(which="minor", length=0); a.set_title(ttl, size=8, color=INK, loc="left", pad=5, weight="bold")
f = plt.figure(figsize=(7.1, 1.65))
for i, (r, nm) in enumerate(((o.r0, "A. Condor 0DTE"), (o.r2, "B. Condor a 2 días"))):
    T = r.trades; T = T.assign(v=100 * T.points / T.max_loss, st=np.where(o.prev(o.rg, T.entry).astype(bool), "Risk-off", "Risk-on"), g=pd.cut(o.prev(o.gx, T.entry), [-1, 1 / 3 - 1e-12, 2 / 3 - 1e-12, 2], labels=["GEX bajo", "GEX medio", "GEX alto"])); G = T.groupby(["st", "g"], observed=False).v
    a = f.add_axes([.08 + .48 * i, .13, .43, .72]); z, n = G.mean().unstack(), G.size().unstack(); heat(a, z.loc[["Risk-on", "Risk-off"]], nm, n.loc[["Risk-on", "Risk-off"]], yl=i == 0); print(nm, z.round(1).to_string(), n.to_string())
f.savefig(O / "h1.pdf")
t = pd.read_parquet("/home/claude/val/z/t_g.parquet"); t["v"] = 100 * t.points / t.max_loss; f = plt.figure(figsize=(7.1, 2.05))
for i, (k, nm) in enumerate(((~t.off.astype(bool), "C. 0DTE por hora, risk-on"), (t.off.astype(bool), "D. 0DTE por hora, risk-off"))):
    z = t[(t.study == "hora") & k].groupby(["a", "b"]).v.mean().unstack(); z.index = [x[:2] + " h" for x in z.index]; z.columns = [x[:2] + " h" for x in z.columns]; a = f.add_axes([.055 + .335 * i, .15, .30, .74]); heat(a, z, nm, yl=i == 0); a.set_xlabel("salida", color=MUT, size=7.4, labelpad=1)
    if i == 0: a.set_ylabel("entrada", color=MUT, size=7.4, labelpad=1)
y = t[(t.study == "plazo") & (t.b == "14:00")]; z = y.assign(s=np.where(y.off.astype(bool), "Risk-off", "Risk-on")).groupby(["a", "s"]).v.mean().unstack()[["Risk-on", "Risk-off"]]; z = z.loc[[str(k) for k in (0, 1, 2, 3, 7, 14, 21, 30)]]; z.index = ["0DTE"] + [f"{k} d" for k in z.index[1:]]
heat(f.add_axes([.785, .15, .205, .74]), z, "E. Por plazo"); print(z.round(1)); f.savefig(O / "h2.pdf")
C = {"HMM 50 + Combo 5": H50, "HMM 25 + Combo 3": o.R["Portafolio + condors"], "SPY": o.R["SPY"], "VBINX": o.R["VBINX (60/40)"], "HMM 25": o.R["Portafolio sin condors"], "HMM 50": o.base("IEF", w_on=.5), "Combo 3": 3 * o.con, "Combo 5": 5 * o.con}
for k, r in C.items(): print(k, {a: round(float(b), 4) for a, b in o.st(r, not k.startswith("Combo")).items()}, ((1 + r).groupby(r.index.year).prod() - 1).round(3).to_dict(), "test", round(float((1 + r["2026-09-04":]).prod() - 1), 4), "dd test", round(float(o.st(r["2026-09-04":])["dd"]), 4))
