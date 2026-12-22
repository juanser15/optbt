"""PDF of zdte_grid_regime-v1.py. Usage: python zdte_grid_regime_report-v1.py WORKDIR REGIME_HISTORY.csv OUT.pdf (regime csv: date, riskOff)"""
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
ALL, days = pd.concat(T.values(), ignore_index=True), D["long"].append(D["gap"]).append(D["recent"])


def daily(t, d):
    return t.groupby("entry").ret.sum().reindex(d, fill_value=0.0)


def st(r, n):
    e = (1 + r).cumprod()
    return dict(n=n, cagr=e.iloc[-1] ** (252 / len(r)) - 1, sharpe=r.mean() / r.std() * 252 ** .5, vol=r.std() * 252 ** .5, dd=(e / e.cummax().clip(lower=1) - 1).min())


def pick(t, kind, tm="13:30", d=.15, w=.5):
    return t[(t.kind == kind) & (t.delta == d) & (t.wing == w) & (t.time == tm)]


def page(no, n=3):
    g = Figure((W, H), facecolor="white")
    g.text(X0, .962, "SPX 0DTE · grilla, eventos y régimen", size=8.5, color=MUTED)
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
    a.xaxis.set_major_locator(md.YearLocator(2))
    a.xaxis.set_major_formatter(md.DateFormatter("%Y"))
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
    g.text(X0, .935, "Entrar más tarde ayuda. Evitar eventos, no.", size=18, weight="bold", va="top")
    y = para(g, .898, ["Iron condor 0DTE del S&P, llevado al cierre. Probé 80 combinaciones de delta, ancho y hora de entrada con", "bid/ask real de 2012 a 2023, y miré después si se repetía en 2023–2025 y 2025–2026.",
                       "Tu régimen separa algo los días, pero al revés de lo esperado: vender rindió un poco más en risk-off."], color=INK)
    S = {"Entrada 13:30": pick(ALL, "condor"), "Entrada 10:30": pick(ALL, "condor", "10:30")}
    head(g, .825, "La hora de entrada es lo que más pesa", "15 delta, alas a 0,5%, a mid, 1% de la cuenta en riesgo por trade. Zonas grises: tu régimen en risk-off.")
    curves(g, [X0 + .035, .47, .70, .305], {k: daily(v, days) for k, v in S.items()})
    rows = []
    for k, v in S.items():
        rows.append(row(f"{k}, 2012 – 2026", st(daily(v, days), len(v))))
        for p in NAMES:
            z = pick(T[p], "condor", k[-5:])
            rows.append(row(f"     {NAMES[p]}", st(daily(z, D[p]), len(z))))
    y = table(g, .428, COL, rows, XS, bold=(0, 4))
    para(g, y - .012, ["El límite: de 2012 a 2023 la ventaja no alcanza a pagar costos. Pagando la mitad del medio spread, la entrada", "de 13:30 pasa de +0,6% a −0,4% anual en ese tramo. En 2023–2025 queda en +4,9% y en 2025–2026, en +3,7%.",
                          "Casi toda la ganancia aparece desde que hay vencimientos todos los días (2022)."], size=8.8)
    pdf.savefig(g)
    # ---- 2 ----
    g = page(2)
    head(g, .935, "La grilla: 80 combinaciones en tres períodos", "Sharpe promedio de cada celda. Azul gana, gris pierde. El patrón útil es el que se repite en las tres columnas.")
    G = {p: pd.Series({k: st(daily(x, D[p]), len(x))["sharpe"] for k, x in t[t.kind == "condor"].groupby(["delta", "wing", "time"])}) for p, t in T.items()}
    cw, gap = .235, .035
    for r, (lev, lab, ttl) in enumerate(((0, "Delta vendida", "Delta y hora de entrada"), (1, "Ancho del ala", "Ancho del ala y hora de entrada"))):
        top = .855 - r * .30
        g.text(X0, top + .012, ttl, size=9.5, weight="bold", va="bottom")
        for i, p in enumerate(NAMES):
            z = G[p].groupby(level=[lev, 2]).mean().unstack()
            a = g.add_axes([X0 + .055 + i * (cw + gap), top - .225, cw, .20])
            a.imshow(z.to_numpy(), cmap=CM, vmin=-1.5, vmax=1.5, aspect="auto", origin="lower")
            for (u, v), q in np.ndenumerate(z.to_numpy()):
                a.text(v, u, es(q), ha="center", va="center", size=8.5, color="white" if q > .95 or q < -1.1 else INK)
            a.set_xticks(range(4), z.columns)
            a.set_yticks(range(len(z)), [es(k * 100, 0) for k in z.index] if lev == 0 else [es(k, 2) + "%" for k in z.index])
            a.tick_params(length=0, labelsize=8, labelleft=i == 0)
            for s in a.spines.values():
                s.set_visible(False)
            a.set_xticks(np.arange(-.5, 4), minor=True); a.set_yticks(np.arange(-.5, len(z)), minor=True)
            a.grid(which="minor", color="white", lw=2.5); a.tick_params(which="minor", length=0)
            a.set_title(NAMES[p], size=8.8, color=MUTED, pad=5)
            if i == 0:
                a.set_ylabel(lab, size=8.3, color=MUTED)
    pos = {p: int(sum(st(daily(x, D[p]), 1)["cagr"] > 0 for _, x in t[t.kind == "condor"].groupby(["delta", "wing", "time"]))) for p, t in T.items()}
    tm = {p: G[p].groupby(level=2).mean() for p in NAMES}
    y = para(g, .285, [f"Entre 12:30 y 13:30 le gana a 10:30 en los tres períodos (Sharpe {es(tm['long']['13:30'])} contra {es(tm['long']['10:30'])}; {es(tm['gap']['13:30'])} contra {es(tm['gap']['10:30'])}; {es(tm['recent']['13:30'])} contra {es(tm['recent']['10:30'])}).",
                       "Con el ancho y la delta no hay regla estable: el ala de 2% gana en dos períodos y es la peor en 2023–2025;", "la delta 5 es la peor en dos y la mejor en el último.",
                       f"Combinaciones con ganancia: {pos['long']} de 80 en 2012–2023, {pos['gap']} en 2023–2025 y {pos['recent']} en 2025–2026.",
                       "Promediando las 80, entrar 13:30 suma cerca de 1 punto básico por día (rango probable: 0,1 a 1,9). Difícil que sea solo azar."])
    para(g, .165, ["Reglas de cierre, condor de 15 delta y 0,5% entrando 10:30, 185 días de 2025–2026, puntos promedio por trade:"], size=9.3, weight="bold")
    q = pd.read_parquet(f"{B}/exits_recent.parquet").groupby("rule").points.mean()
    table(g, .142, ["", "Al cierre", "Stop 3x", "Toque", "Stop 2x", "TP 50% + SL 2x", "TP 50%"], [["Puntos"] + [es(q[k]) for k in ("hold", "SL 3x", "touch", "SL 2x", "TP 50% + SL 2x", "TP 50%")]], [X0, .28, .40, .52, .64, .81, X1])
    pdf.savefig(g)
    # ---- 3 ----
    g = page(3)
    head(g, .935, "Eventos: esos días pagaron más, no menos", "Retorno promedio por día, en puntos básicos de la cuenta. Promedio de los 80 condors, 2012 – 2026.")
    c = ALL[ALL.kind == "condor"]
    m = c.groupby("entry").agg(ret=("ret", "mean"), off=("off", "first"), **{k: (k, "first") for k in ("FOMC", "jobs", "CPI", "chair")})
    no = ~m[["FOMC", "jobs", "CPI", "chair"]].any(axis=1)
    I = [("CPI", m.CPI), ("FOMC", m.FOMC), ("Empleo", m.jobs), ("Presidente Fed", m.chair), ("Sin evento", no)]

    def bars(box, L):
        a = g.add_axes(box)
        for k in a.spines.values():
            k.set_visible(False)
        v = [z[1] for z in L]
        k = np.arange(len(L))[::-1]
        a.barh(k, v, height=.52, color=[BLUE if q >= 0 else GREY for q in v])
        a.axvline(0, color="#aab2bc", lw=.8)
        a.set_yticks(k, [f"{z[0]} ({z[2]})" for z in L]); a.set_xticks([])
        a.tick_params(length=0, labelsize=8.6, labelcolor=INK)
        mx = max(map(abs, v)); a.set_xlim(min(0, min(v)) - .22 * mx, max(v) + .22 * mx)
        for i, q in zip(k, v):
            a.annotate(es(q, 1), (q, i), xytext=(5 if q >= 0 else -5, 0), textcoords="offset points", va="center", ha="left" if q >= 0 else "right", size=8.6)

    bars([X0 + .17, .765, .60, .12], [(k, m.ret[z].mean() * 1e4, int(z.sum())) for k, z in I])
    para(g, .75, ["Saltear FOMC, empleo o CPI no mejora: en promedio la prima cubrió el movimiento. Solo los días del presidente", "de la Fed dieron negativo, con 45 casos. Ninguna diferencia es lo bastante grande como para descartar el azar."], size=8.8)
    head(g, .69, "Tu régimen: vender rindió algo más en risk-off", "Condor de 15 delta, 0,5%, entrada 13:30. Régimen del cierre anterior.")
    a, u = pick(ALL, "condor"), pick(ALL, "put spread")
    V = {"Condor siempre": a, "Solo risk-on": a[~a.off], "Solo risk-off": a[a.off], "Put on / call off": pd.concat([u[~u.off], pick(ALL, "call spread")[lambda x: x.off]])}
    curves(g, [X0 + .035, .40, .68, .245], {k: daily(v, days) for k, v in V.items()})
    V["Condor, doble riesgo en risk-off"] = a.assign(ret=np.where(a.off, 2 * a.ret, a.ret))
    w = pd.concat([u[~u.off], pick(ALL, "long straddle", d=0, w=0)[lambda x: x.off]])
    V["Put spread on / straddle comprado off"] = w
    L = {"Put on / call off": "Put spread en risk-on, call spread en risk-off", "Solo risk-on": "Condor solo en risk-on", "Solo risk-off": "Condor solo en risk-off"}
    y = table(g, .362, COL, [row(L.get(k, k), st(daily(v, days), len(v))) for k, v in V.items()], XS, bold=(0,))
    pt = {p: [pick(T[p], "condor")[lambda x: x.off == z].points.mean() for z in (False, True)] for p in NAMES}
    y = para(g, y - .008, ["Puntos por trade, risk-on contra risk-off: " + "; ".join(f"{NAMES[p]}: {es(v[0])} / {es(v[1])}" for p, v in pt.items()) + ".",
                           "Ningún switch le gana con claridad a vender siempre. Con regímenes al azar, una diferencia así aparece 1 de cada 5 veces."], size=8.8)
    g.text(X0, y - .012, "Conclusión", size=11.5, weight="bold", va="top")
    para(g, y - .035, ["Lo único que se sostiene en los tres períodos es entrar más tarde. No usaría filtro de eventos ni apagaría la venta en", "risk-off. El régimen queda como candidato para ajustar tamaño, todavía sin prueba suficiente."], size=9.3)
    g.text(X0, .045, "2012–2023: bid/ask por hora. 2023–2025: precios ajustados a trades por hora, entrada en la hora siguiente. 2025–2026: bid/ask por minuto.\n$0,65 por contrato. El período desde el 4 de septiembre de 2026 sigue reservado y no se tocó.", size=7.5, color=MUTED, va="top", linespacing=1.5)
    pdf.savefig(g)
    pdf.infodict()["Title"] = "SPX 0DTE: grilla, eventos y régimen"
for k, v in V.items():
    print(k, {a_: round(float(b), 4) for a_, b in st(daily(v, days), len(v)).items()})
print({p: (pos[p]) for p in pos}, m.groupby("off").ret.mean() * 1e4, pt)
