"""PDF of zdte_grid_regime-v1.py, January 2023 on only: before that SPX did not expire every day for a full year. Usage: python zdte_grid_regime_report-v2.py WORKDIR REGIME_HISTORY.csv OUT.pdf (regime csv: date, riskOff)"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as md
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

B, RG, OUT = sys.argv[1:4]
BLUE, SOFT, INK, MUTED, LINE, GREY = "#1f5fa8", "#9dbbdc", "#1b2430", "#6b7684", "#d9dee4", "#a7afb9"
CM = LinearSegmentedColormap.from_list("d", ["#8a94a3", "#f5f7f9", "#1f5fa8"])
matplotlib.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"], "pdf.fonttype": 42, "font.size": 9, "text.color": INK, "axes.edgecolor": LINE,
                            "xtick.color": MUTED, "ytick.color": MUTED, "lines.solid_joinstyle": "round", "lines.solid_capstyle": "round"})
W, H, X0, X1 = 8.27, 11.69, .08, .92
es = lambda v, d=2: f"{v:.{d}f}".replace(".", ",").replace("-", "−")
pc = lambda v, d=1: es(v * 100, d) + "%"
rg = pd.read_csv(RG, parse_dates=["date"]).set_index("date").riskOff.astype(bool)
NAMES = {"long": "2012 – 2023", "gap": "2023 – 2025", "recent": "2025 – 2026"}
D, T = {}, {}
for p in NAMES:
    D[p] = pd.DatetimeIndex(pd.read_parquet(f"{B}/days_{p}.parquet").day)
    t = pd.read_parquet(f"{B}/trades_{p}.parquet")
    t["off"] = rg.to_numpy()[rg.index.searchsorted(t.entry) - 1]                 # state at the previous close
    for e in ("FOMC", "jobs", "CPI", "chair"):
        t[e] = t.events.str.split("+").map(lambda x: e in x)
    T[p] = t
START, CUT = pd.Timestamp("2023-01-01"), pd.Timestamp("2025-01-01")
ALL, days = pd.concat(T.values(), ignore_index=True), D["long"].append(D["gap"]).append(D["recent"])
ALL, days = ALL[ALL.entry >= START], days[days >= START]
NAMES = {"all": "2023 – 2026", "a": "2023 – 2024", "b": "2025 – sep 2026"}
D = {"all": days, "a": days[days < CUT], "b": days[days >= CUT]}
T = {"all": ALL, "a": ALL[ALL.entry < CUT], "b": ALL[ALL.entry >= CUT]}


def daily(t, d):
    return t.groupby("entry").ret.sum().reindex(d, fill_value=0.0)


def st(r, n):
    e = (1 + r).cumprod()
    return dict(n=n, cagr=e.iloc[-1] ** (252 / len(r)) - 1, sharpe=r.mean() / r.std() * 252 ** .5, vol=r.std() * 252 ** .5, dd=(e / e.cummax().clip(lower=1) - 1).min())


def pick(t, kind, tm="13:30", d=.15, w=.5):
    return t[(t.kind == kind) & (t.delta == d) & (t.wing == w) & (t.time == tm)]


def page(no, n=3):
    g = Figure((W, H), facecolor="white")
    g.text(X0, .962, "SPX 0DTE · 2023 – 2026 · grilla, eventos y régimen", size=8.5, color=MUTED)
    g.text(X1, .962, f"{no}/{n}", size=8.5, color=MUTED, ha="right")
    return g


def ax(g, x, y, w, h, fmt=None):
    a = g.add_axes([x, y, w, h])
    for k in ("top", "right", "left"):
        a.spines[k].set_visible(False)
    a.tick_params(length=0, labelsize=8)
    a.grid(axis="y", color="#eef1f4", lw=.8)
    a.set_axisbelow(True)
    if fmt:
        a.yaxis.set_major_formatter(FuncFormatter(fmt))
    return a


def curves(g, box, S, regime=True):
    """weekly points, names at the end of each line, risk-off shaded, the main line first in S"""
    a = ax(g, *box, lambda v, _: pc(v, 0))
    if regime:
        o = rg.reindex(days, method="ffill").shift(1, fill_value=False).to_numpy()
        b = np.flatnonzero(np.diff(np.r_[0, o.astype(int), 0]))
        for i, j in zip(b[::2], b[1::2]):
            a.axvspan(days[i], days[min(j, len(days) - 1)], color="#f1f3f6", lw=0, zorder=0)
    ends = []
    for (nm, r), (c, lw) in list(zip(S.items(), [(BLUE, 2.1), (INK, 1.3), (GREY, 1.3), (SOFT, 1.5)]))[::-1]:
        e = ((1 + r).cumprod() - 1)
        w = e.groupby(pd.Grouper(freq="W")).last().dropna()
        a.plot(w.index, w, color=c, lw=lw, zorder=3 + (c == BLUE))
        ends.append([w.iloc[-1], nm, c, e.iloc[-1]])
    lo, hi = a.get_ylim()
    gap, y = (hi - lo) * .062, -1e9
    for v, nm, c, _ in sorted(ends):
        y = max(v, y + gap)
        a.annotate(nm, (w.index[-1], v), xytext=(1.012, y), textcoords=("axes fraction", "data"), color=c if c != SOFT else "#6f93bb", size=8.3, va="center", weight="bold" if c == BLUE else "normal", annotation_clip=False)
    a.axhline(0, color="#aab2bc", lw=.8, zorder=1)
    a.set_xlim(days[0], days[-1])
    a.xaxis.set_major_locator(md.MonthLocator((1, 7)))
    a.xaxis.set_major_formatter(md.DateFormatter("%m/%Y"))
    return a


def table(g, y, cols, rows, xs, bold=(), size=8.6):
    for i, (x, c) in enumerate(zip(xs, cols)):
        g.text(x, y, c, size=7.8, color=MUTED, ha="left" if i == 0 else "right", va="top")
    y -= .019
    for k, r in enumerate(rows):
        g.add_artist(Line2D([X0, X1], [y + .005, y + .005], color="#eef1f4", lw=.8))
        for i, (x, c) in enumerate(zip(xs, r)):
            g.text(x, y, c, size=size, ha="left" if i == 0 else "right", va="top", weight="bold" if k in bold else "normal")
        y -= .0195
    return y


def para(g, y, lines, size=9.3, lead=.0175, **k):
    for l in lines:
        g.text(X0, y, l, size=size, va="top", **k)
        y -= lead
    return y


def head(g, y, a, sub=None):
    g.text(X0, y, a, size=11.5, weight="bold", va="top")
    if sub:
        g.text(X0, y - .019, sub, size=8.3, color=MUTED, va="top")


row = lambda nm, s: [nm, f"{s['n']:,}".replace(",", "."), pc(s["cagr"]), es(s["sharpe"]), pc(s["vol"]), pc(s["dd"])]
COL, XS = ["", "Trades", "CAGR", "Sharpe", "Volatilidad", "Caída máx."], [X0, .52, .62, .71, .82, X1]
with PdfPages(OUT) as pdf:
    # ---- 1 ----
    g = page(1)
    g.text(X0, .935, "Vender 0DTE funcionó desde 2023; el risk-off pagó mejor", size=16.5, weight="bold", va="top")
    y = para(g, .900, ["Iron condor 0DTE del S&P, llevado al cierre: 921 ruedas, todas con vencimiento en el día.", "Probé 80 combinaciones de delta, ancho y hora, y después sumé eventos y tu régimen.",
                       "Entre las dos mitades del período cambia mucho: 2023–2024 fue flojo y la mayor parte de la ganancia es de 2025–2026."])
    S = {"Entrada 13:30": pick(ALL, "condor"), "Entrada 10:30": pick(ALL, "condor", "10:30")}
    head(g, .825, "Entrar 13:30 rinde lo mismo, con la mitad de la caída", "15 delta, alas a 0,5%, a mid, 1% de la cuenta en riesgo por trade. Zonas grises: tu régimen en risk-off.")
    curves(g, [X0 + .035, .485, .70, .29], {k: daily(v, days) for k, v in S.items()})
    rows = []
    for k, v in S.items():
        for p in NAMES:
            z = pick(T[p], "condor", k[-5:])
            rows.append(row(f"{k}, {NAMES[p]}" if p == "all" else f"     {NAMES[p]}", st(daily(z, D[p]), len(z))))
    y = table(g, .443, COL, rows, XS, bold=(0, 3))
    para(g, y - .012, ["Aguanta costos: vendiendo al bid y comprando al ask en las cuatro patas, 13:30 queda en +3,3% anual (Sharpe 0,94)", "y 10:30 en +2,8% (Sharpe 0,60).",
                          "La diferencia de retorno entre horarios no se distingue del azar. Lo que mejora es el riesgo."], size=9)
    pdf.savefig(g)
    # ---- 2 ----
    g = page(2)
    head(g, .935, "La grilla: 80 combinaciones", "Sharpe promedio de cada celda. Azul gana, gris pierde.")
    G = {p: pd.Series({k: st(daily(x, D[p]), len(x))["sharpe"] for k, x in t[t.kind == "condor"].groupby(["delta", "wing", "time"])}) for p, t in T.items()}
    cw, gap = .235, .035
    for r, (lev, lab, ttl) in enumerate(((0, "Delta vendida", "Delta y hora de entrada"), (1, "Ancho del ala", "Ancho del ala y hora de entrada"))):
        top = .855 - r * .30
        g.text(X0, top + .012, ttl, size=9.5, weight="bold", va="bottom")
        for i, p in enumerate(NAMES):
            z = G[p].groupby(level=[lev, 2]).mean().unstack()
            a = g.add_axes([X0 + .055 + i * (cw + gap), top - .225, cw, .20])
            a.imshow(z.to_numpy(), cmap=CM, vmin=-2, vmax=2, aspect="auto", origin="lower")
            for (u, v), q in np.ndenumerate(z.to_numpy()):
                a.text(v, u, es(q), ha="center", va="center", size=8.5, color="white" if q > 1.2 else INK)
            a.set_xticks(range(4), z.columns)
            a.set_yticks(range(len(z)), [es(k * 100, 0) for k in z.index] if lev == 0 else [es(k, 2) + "%" for k in z.index])
            a.tick_params(length=0, labelsize=8, labelleft=i == 0)
            for q in a.spines.values():
                q.set_visible(False)
            a.set_xticks(np.arange(-.5, 4), minor=True); a.set_yticks(np.arange(-.5, len(z)), minor=True)
            a.grid(which="minor", color="white", lw=2.5); a.tick_params(which="minor", length=0)
            a.set_title(NAMES[p], size=8.8, color=INK if p == "all" else MUTED, weight="bold" if p == "all" else "normal", pad=5)
            if i == 0:
                a.set_ylabel(lab, size=8.3, color=MUTED)
    pos = {p: int((G[p] > 0).sum()) for p in G}
    tm = {p: G[p].groupby(level=2).mean() for p in NAMES}
    y = para(g, .285, [f"13:30 es la mejor hora en promedio en las dos mitades: Sharpe {es(tm['a']['13:30'])} contra {es(tm['a']['10:30'])} de 10:30, y {es(tm['b']['13:30'])} contra {es(tm['b']['10:30'])}.",
                       "Delta 15 a 30 da parecido. Delta 5 fue la peor. El ala de 2% rinde menos que las de 0,25% a 1%.",
                       f"Combinaciones con Sharpe positivo: {pos['a']} de 80 en 2023–2024 y {pos['b']} de 80 en 2025–2026.",
                       "No elegiría la celda ganadora: la mejor de 2023–2024 salió en el puesto 43 en 2025–2026. Sirve la zona, no el punto."])
    para(g, .175, ["Reglas de cierre: 15 delta, 0,5%, entrada 10:30, minuto a minuto, dic 2025 – sep 2026 (185 trades)"], size=9.3, weight="bold")
    q = pd.read_parquet(f"{B}/exits_recent.parquet").groupby("rule").points.mean()
    y = table(g, .152, ["", "Al cierre", "Stop 3x", "Toque", "Stop 2x", "TP 50% + SL 2x", "TP 50%"], [["Puntos por trade"] + [es(q[k]) for k in ("hold", "SL 3x", "touch", "SL 2x", "TP 50% + SL 2x", "TP 50%")]], [X0, .32, .43, .54, .65, .81, X1])
    pdf.savefig(g)
    # ---- 3 ----
    g = page(3)
    head(g, .935, "Tu régimen: el risk-off pagó mejor", "Condor de 15 delta, 0,5%, entrada 13:30. Usa el régimen del cierre anterior. Risk-off fue el 30% de las ruedas.")
    a, e = pick(ALL, "condor"), pick(ALL, "condor", "10:30")
    u = pick(ALL, "put spread")
    dbl = lambda x: x.assign(ret=np.where(x.off, 2 * x.ret, x.ret))
    V = {"Siempre": a, "Doble en risk-off": dbl(a), "Solo risk-on": a[~a.off], "Solo risk-off": a[a.off]}
    curves(g, [X0 + .035, .625, .69, .255], {k: daily(v, days) for k, v in V.items()})
    V["Put spread en risk-on, call spread en risk-off"] = pd.concat([u[~u.off], pick(ALL, "call spread")[lambda x: x.off]])
    V["Condor en risk-on, straddle comprado en risk-off"] = pd.concat([a[~a.off], pick(ALL, "long straddle", d=0, w=0)[lambda x: x.off]])
    y = table(g, .585, COL, [row(k, st(daily(v, days), len(v))) for k, v in V.items()], XS, bold=(0,))
    f = lambda x: st(daily(x, days), len(x))
    y = para(g, y - .008, [f"Con entrada 10:30 el contraste es mayor: Sharpe {es(f(e[~e.off])['sharpe'])} en risk-on y {es(f(e[e.off])['sharpe'])} en risk-off. Se repite en las dos mitades del período.",
                           "Con regímenes puestos al azar, una diferencia así aparece 1 de cada 20 veces a las 10:30 y 1 de cada 5 a las 13:30.",
                           "Apagar la venta en risk-off, o comprar straddles ahí, fue lo peor. Doblar el tamaño mejora apenas el Sharpe."], size=9)
    c = ALL[ALL.kind == "condor"]
    m = c.groupby("entry").agg(ret=("ret", "mean"), **{k: (k, "first") for k in ("FOMC", "jobs", "CPI", "chair")})
    no = ~m[["FOMC", "jobs", "CPI", "chair"]].any(axis=1)
    I = [("CPI", m.CPI), ("FOMC", m.FOMC), ("Empleo", m.jobs), ("Presidente Fed", m.chair), ("Sin evento", no)]
    y -= .018
    head(g, y, "Eventos: saltearlos no mejora", "Retorno promedio por día, en puntos básicos de la cuenta. Promedio de los 80 condors.")
    b = g.add_axes([X0 + .17, y - .145, .60, .098])
    for k in b.spines.values():
        k.set_visible(False)
    v = [m.ret[z].mean() * 1e4 for _, z in I]
    k = np.arange(len(I))[::-1]
    b.barh(k, v, height=.52, color=[BLUE if q > .05 else GREY for q in v]); b.axvline(0, color="#aab2bc", lw=.8)
    b.set_yticks(k, [f"{n} ({int(z.sum())})" for n, z in I]); b.set_xticks([]); b.tick_params(length=0, labelsize=8.6, labelcolor=INK)
    b.set_xlim(-.1, max(v) * 1.15)
    for i, q in zip(k, v):
        b.annotate(es(q, 1), (max(q, 0), i), xytext=(5, 0), textcoords="offset points", va="center", size=8.6)
    z = a[~(a.FOMC | a.jobs | a.CPI | a.chair)]
    y = para(g, y - .158, [f"Sin ningún día de evento, el condor de 13:30 pasa de Sharpe {es(f(a)['sharpe'])} a {es(f(z)['sharpe'])}, con menos retorno ({pc(f(a)['cagr'])} a {pc(f(z)['cagr'])}).", "Son pocos casos por evento: ninguna diferencia permite descartar el azar."], size=9)
    g.text(X0, y - .010, "Conclusión", size=11.5, weight="bold", va="top")
    para(g, y - .033, ["Condor de 15 a 20 delta, alas de 0,5%, entrada 13:30, llevado al cierre, sin filtro de eventos. El régimen sirve para", "no achicarse en risk-off; para doblar el tamaño falta más evidencia. Y la mayor parte de la ganancia es de 2025–2026."], size=9.3)
    g.text(X0, .045, "Ene–ago 2023: bid/ask por hora. Ago 2023 – dic 2025: precios ajustados a trades por hora, entrada en la hora siguiente (14:00 y 11:00).\nDesde dic 2025: bid/ask por minuto. $0,65 por contrato. El período desde el 4 de septiembre de 2026 sigue reservado y no se tocó.", size=7.2, color=MUTED, va="top", linespacing=1.5)
    pdf.savefig(g)
    pdf.infodict()["Title"] = "SPX 0DTE 2023-2026: grilla, eventos y régimen"
