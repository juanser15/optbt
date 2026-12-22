"""PDF: SPX condors by regime, prior-day GEX, event dates, hour, wing and tenor, 2023 to 3 Sep 2026. Reads the outputs of regime_condor_study / regime_gex_*.
Usage: python regime_gex_report-v2.py WORKDIR OUT.pdf"""
import pickle
import sys

import matplotlib.ticker

src = open("examples/rv/zdte_grid_regime_report-v2.py").read()
B, OUT = sys.argv[1:3]
sys.argv = ["x", B, "/mnt/user-data/uploads/ea8fd8be-spx-regime-history_1.csv", OUT]
exec(src.split("rg = pd.read_csv")[0]); rg = pd.read_csv(RG, parse_dates=["date"]).set_index("date").riskOff.astype(bool)
exec("def daily(" + src.split("def daily(")[1].split("def pick(")[0])
exec("def page(" + src.split("def page(")[1].split("with PdfPages(OUT) as pdf:")[0])
TITLE = "Condors del S&P · 2023 – 2026 · GEX, régimen y plazos"
_pg = page


def page(no, n=4):
    g = Figure((W, H), facecolor="white"); g.text(X0, .962, TITLE, size=8.5, color=MUTED); g.text(X1, .962, f"{no}/{n}", size=8.5, color=MUTED, ha="right"); return g


P8 = pickle.load(open(f"{B}/s8.pkl", "rb")); Z, o, q = P8["Z"], P8["o"], P8["q"]
days = pd.read_parquet(f"{B}/study_daily_hour.parquet").index; N = len(days); one = np.ones(N)
t = pd.read_parquet(f"{B}/t_g.parquet"); x = pd.read_parquet(f"{B}/intra.parquet")
gx = pd.Series(np.where(q < 1/3, "bajo", np.where(q >= 2/3, "alto", "medio")), days)


def port(P):
    r = np.zeros(N)
    for k, w in P:
        e, d, v, _ = Z[k]; np.add.at(r, d, v * np.asarray(w, float)[e])
    return pd.Series(r, days)


def cnt(P): return sum(int((np.asarray(w, float)[Z[k][0][np.unique(Z[k][0], return_index=True)[1]]] > 0).sum()) for k, w in P)


def rule(f): return {"Combinación": [(("14:00", 2, f), ~o & (q >= 1/3)), (("14:00", 0, f), o)], "0DTE siempre": [(("14:00", 0, f), one)], "2 días siempre": [(("14:00", 2, f), one)], "Solo régimen": [(("14:00", 2, f), ~o), (("14:00", 0, f), o)]}


def heat(g, box, z, ttl, left=True, vm=5., bold=False):
    a = g.add_axes(box); M = np.ma.masked_invalid(z.to_numpy(float)); cm = CM.copy(); cm.set_bad("white")
    a.imshow(M, cmap=cm, vmin=-vm, vmax=vm, aspect="auto")
    for (u, v), w in np.ndenumerate(z.to_numpy(float)):
        if w == w: a.text(v, u, es(w, 1), ha="center", va="center", size=7.8, color="white" if w > .62 * vm else INK)
    a.set_xticks(range(z.shape[1]), z.columns); a.set_yticks(range(z.shape[0]), z.index); a.tick_params(length=0, labelsize=7.6, labelleft=left)
    for s in a.spines.values(): s.set_visible(False)
    a.set_xticks(np.arange(-.5, z.shape[1]), minor=True); a.set_yticks(np.arange(-.5, z.shape[0]), minor=True); a.grid(which="minor", color="white", lw=2.2); a.tick_params(which="minor", length=0)
    a.set_title(ttl, size=8.8, color=INK, pad=5); return a


H1 = ["10h", "11h", "12h", "13h", "14h", "15h"]
def mat(m):
    u = t[(t.study == "hora") & m]; z = u.groupby(["a", "b"]).ret.mean().unstack() * 1e4; z.index = [i[:2] + "h" for i in z.index]; z.columns = [("cierre" if c == "16:00" else c[:2] + "h") for c in z.columns]; return z


bp = lambda a, c: (c / a - 1) * 1e4
y = x.drop(pd.Timestamp("2025-04-09")); y["g"] = gx.reindex(y.index); hh = [10, 11, 12, 13, 14, 15]
rms = lambda z: [np.sqrt((bp(z[f"F{h}"], z[f"F{h+1}"] if h < 15 else z.C) ** 2).mean()) for h in hh]


def lines(g, box, S, ttl):
    a = ax(g, *box); k = np.arange(6)
    for (n, z), (c, lw) in zip(S.items(), [(BLUE, 2.2), (GREY, 1.6), (INK, 1.5)]):
        v = rms(z); a.plot(k, v, color=c, lw=lw, marker="o", ms=4); a.annotate(n, (5, v[-1]), xytext=(8, 0), textcoords="offset points", va="center", size=8.3, color=c if c != GREY else MUTED, weight="bold" if c == BLUE else "normal")
        for i in (0, 5): a.annotate(es(v[i], 0), (i, v[i]), xytext=(0, 6), textcoords="offset points", ha="center", size=7.6)
    a.set_xticks(k, [f"{h} a {h+1}h" for h in hh]); a.set_ylim(0, None); a.set_xlim(-.3, 5.1); return a


def gbars(g, box, L, A, names, cols=(GREY, BLUE), d=1, unit=""):
    a = ax(g, *box); k = np.arange(len(L)); a.axhline(0, color="#aab2bc", lw=.8); w = .8 / len(A)
    for i, (v, c, n) in enumerate(zip(A, cols, names)):
        a.bar(k + (i - (len(A) - 1) / 2) * w, v, w * .92, color=c, label=n)
        for u, r in zip(k + (i - (len(A) - 1) / 2) * w, v): a.annotate(es(r, d) + unit, (u, r), xytext=(0, 3 if r >= 0 else -3), textcoords="offset points", ha="center", va="bottom" if r >= 0 else "top", size=7.2)
    a.set_xticks(k, L); a.set_yticks([]); lo, hi = a.get_ylim(); a.set_ylim(lo - .1 * (hi - lo), hi + .16 * (hi - lo)); a.legend(frameon=False, ncol=len(A), fontsize=8, loc="lower right", bbox_to_anchor=(1, .98)); return a


mean = lambda k, m=None: (lambda u: (u if m is None else u[m(u)]).ret.mean() * 1e4)(t[t.k == k])
with PdfPages(OUT) as pdf:
    g = page(1)
    g.text(X0, .935, "Las señales sirven para elegir el plazo, no el tamaño", size=17.5, weight="bold", va="top")
    para(g, .899, ["Con GEX y régimen del cierre anterior, la regla que mejor funcionó en 2023 – 2026 es:",
                   "·  Risk-off: vender el condor 0DTE.", "·  Risk-on con GEX medio o alto: vender el de 2 días, que cobra también la noche.", "·  Risk-on con GEX bajo: no operar."])
    A = {k: port(v) for k, v in rule(0.).items()}; names = ("Combinación", "0DTE siempre", "2 días siempre")
    head(g, .812, "Arriesgando 1% y 3% de la cuenta por trade", "Entrada 14h NY, 15 delta vendida, 5 delta comprada, ejecutado a mid. Zonas grises: risk-off. ")
    lim = {f: [((1 + f * A[k]).cumprod() - 1) for k in names] for f in (1, 3)}; top = max(z.max() for z in lim[3]); bot = min(z.min() for z in lim[3])
    for f, yb, hh_ in ((1, .625, .135), (3, .425, .165)):
        g.text(X0, yb + hh_ + .006, f"{f}% por trade", size=9.5, weight="bold")
        a_ = curves(g, [X0 + .035, yb, .70, hh_], {k: f * A[k] for k in names}); a_.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(.05 if f == 1 else .2))
    n_ = {k: cnt(v) for k, v in rule(0.).items()}; rows = []
    for f in (1, 3):
        for k in names: rows.append(row(f"{k}, {f}%", st(f * A[k], n_[k])) + [pc((f * A[k]).min())])
    yy = table(g, .392, COL + ["Peor día"], rows, [X0, .46, .56, .65, .76, .855, X1], bold=(0, 3)); cut = pd.Timestamp("2025-01-01"); hs = lambda s: (es(st(s[:cut], 0)["sharpe"]), es(st(s[cut:], 0)["sharpe"]))
    a, b = hs(A["Combinación"]), hs(A["0DTE siempre"])
    print(rows)
    yy = para(g, yy - .010, ["El 3% multiplica retorno, volatilidad y caída por casi 3. El Sharpe no cambia: es la misma estrategia, más grande.",
                        f"Mejora en las dos mitades. Sharpe 2023–2024: {a[0]} contra {b[0]} de 0DTE siempre. Sharpe 2025–2026: {a[1]} contra {b[1]}.",
                        "Con las mismas reglas y señales corridas al azar, solo 1 o 2 de cada 1.000 llegan a este Sharpe. Igual no está probada:", "elegí la regla después de ver estos mismos datos, entre unas 60 variantes. Septiembre a diciembre de 2026 sigue sin mirar.",
                        "Sin el GEX, solo con el régimen, el Sharpe es 1,70: el GEX lo lleva a 1,93. Las fechas de eventos no agregan nada claro."], size=9)
    pdf.savefig(g)

    g = page(2)
    head(g, .935, "GEX del cierre anterior: se mueve menos, y la prima ya lo sabe", "Movimiento típico del S&P por hora en la rueda siguiente, puntos básicos. Tercios contra el último año.")
    lines(g, [X0 + .02, .745, .70, .135], {"GEX alto": y[y.g == "alto"], "GEX medio": y[y.g == "medio"], "GEX bajo": y[y.g == "bajo"]}, "")
    R = {k: y[y.g == k] for k in ("bajo", "medio", "alto")}
    g.text(X0, .705, "De 14h al cierre: straddle cobrado contra movimiento real, puntos básicos", size=9.5, weight="bold", va="top")
    gbars(g, [X0 + .02, .585, .74, .085], ["GEX bajo", "GEX medio", "GEX alto"], [[z.S14.mean() for z in R.values()], [bp(z.F14, z.C).abs().mean() for z in R.values()]], ["Prima", "Movimiento real"], (BLUE, GREY), 0)
    para(g, .553, ["Tu hallazgo se confirma: con GEX bajo el S&P se mueve entre 60% y 110% más que con GEX alto, según la hora.", "Pero el 0DTE ya cobra casi toda esa diferencia: vender y llevar al cierre rinde parecido en los tres tercios."], size=9.2)
    head(g, .497, "Abrir y cerrar a distintas horas", "Condor 0DTE de 15 delta y 0,5%. Puntos básicos de la cuenta por trade, a mid. Fila: entrada. Columna: salida.")
    for i, k in enumerate(("bajo", "medio", "alto")): heat(g, [X0 + .035 + i * .272, .255, .25, .185], mat(t.g == k), f"GEX {k}", i == 0)
    para(g, .222, ["Con GEX bajo, abrir a las 11 y cerrar antes del final pierde en todas las combinaciones. Es el efecto más firme del GEX", "en 0DTE: la diferencia con GEX alto aparece por azar en menos de 1 de cada 100 pruebas para salidas a las 12, 13 y 14h.",
                          "Con GEX alto se gana poco, entre 0,6 y 1,1 pb por trade: el GEX sirve más para saber cuándo no hacerlo.", "En general, casi toda la ganancia del 0DTE está en llevarlo al cierre."], size=9.2)
    pdf.savefig(g)

    g = page(3)
    head(g, .935, "Régimen: volatilidad por hora", "Movimiento típico del S&P por tramo, puntos básicos. Sin el 9 de abril de 2025.")
    lines(g, [X0 + .02, .765, .70, .12], {"Risk-off": y[y.off], "Risk-on": y[~y.off]}, "")
    head(g, .72, "Abrir y cerrar a distintas horas", "Condor 0DTE de 15 delta y 0,5%. Puntos básicos de la cuenta por trade, a mid.")
    for i, (n, m) in enumerate((("Risk-on", ~t.off), ("Risk-off", t.off))): heat(g, [X0 + .035 + i * .39, .48, .355, .18], mat(m), n, i == 0)
    para(g, .45, ["En los dos regímenes, cerrar antes del final no deja nada. En risk-off, llevar al cierre lo abierto desde las 11h rinde", "entre 2 y 3 pb por trade; en risk-on, menos de 1. Por separado, casi ninguna de estas diferencias descarta el azar."], size=9.2)
    head(g, .395, "Alas cortas o largas", "0DTE, entrada 14h, llevado al cierre. Retorno por año y Sharpe, a mid.")
    WN = ["5 puntos", "10 puntos", "0,25%", "0,5%", "1%", "2%"]
    def shw(w, f, m): e, d, v, _ = Z[(w, f)]; r = np.zeros(N); np.add.at(r, d, np.where(o[e] == m, v, 0)); return st(pd.Series(r, days), 0)["sharpe"]
    def cg(w, m): e, d, v, _ = Z[(w, 0.)]; z = np.zeros(N); np.add.at(z, d, np.where(o[e] == m, v, 0)); return 100 * st(pd.Series(z, days), 0)["cagr"]
    g.text(X0 + .02, .332, "CAGR", size=9, weight="bold"); gbars(g, [X0 + .02, .185, .40, .13], WN, [[cg(w, False) for w in WN], [cg(w, True) for w in WN]], ["Risk-on", "Risk-off"], unit="%")
    g.text(X0 + .45, .332, "Sharpe", size=9, weight="bold"); gbars(g, [X0 + .45, .185, .40, .13], WN, [[shw(w, 0., False) for w in WN], [shw(w, 0., True) for w in WN]], ["Risk-on", "Risk-off"])
    para(g, .148, ["Con el mismo riesgo máximo, las alas cortas rinden más porque entran más contratos, y también se mueven más.", "En risk-on convienen cortas, de 5 a 10 puntos. En risk-off las largas, de 0,5% a 2%, tienen mejor Sharpe,", "pero ganan menos por cada dólar en riesgo."], size=9.2)
    pdf.savefig(g)

    g = page(4)
    TN = ["0", "1", "2", "3", "7", "14", "30"]; keep = lambda k, m: (lambda u: 100 * u.points.sum() / u.premium.sum())(t[(t.k == k) & m])
    head(g, .935, "Plazos: en risk-off, más corto", "Porcentaje de la prima que quedó, según días al vencimiento. Entrada 14h, 15 delta / 5 delta, llevado al vencimiento.")
    gbars(g, [X0 + .02, .765, .80, .115], TN, [[keep(f"plazo|{k}|14:00", ~t.off) for k in TN], [keep(f"plazo|{k}|14:00", t.off) for k in TN]], ["Risk-on", "Risk-off"], d=0, unit="%")
    gbars(g, [X0 + .02, .595, .80, .115], TN, [[keep(f"plazo|{k}|14:00", t.g == "bajo") for k in TN], [keep(f"plazo|{k}|14:00", t.g == "alto") for k in TN]], ["GEX bajo", "GEX alto"], d=0, unit="%")
    para(g, .562, ["Es al revés de lo que pensabas: en risk-off, de 1 a 3 días pierde, cuando la noche se mueve más de lo que se cobra.", "El 0DTE los evita. En risk-on esa noche sí se cobra. Con GEX bajo, de 2 a 14 días pierde; con GEX alto, gana.",
                          "Primer día de risk-off: no hay caída extrema. En 19 cambios de señal, el S&P subió 0,16% en promedio ese día."], size=9.2)
    head(g, .49, "Las tres señales juntas", "Puntos básicos de la cuenta por trade, entrada 14h. Entre paréntesis, cantidad de trades.")
    def cell(k, m): u = t[(t.k == k) & m]; return f"{es(u.ret.mean()*1e4, 1)} ({len(u)})"
    ev = t.FOMC if "FOMC" in t else t.events.str.contains("FOMC|CPI|jobs")
    M = [("Risk-on, GEX bajo", ~t.off & (t.g == "bajo")), ("Risk-on, GEX medio", ~t.off & (t.g == "medio")), ("Risk-on, GEX alto", ~t.off & (t.g == "alto")), ("Risk-off, GEX bajo", t.off & (t.g == "bajo")), ("Risk-off, GEX medio", t.off & (t.g == "medio")), ("Risk-off, GEX alto", t.off & (t.g == "alto")), ("Día de FOMC, CPI o empleo", ev), ("Resto de los días", ~ev)]
    yy = table(g, .447, ["", "0DTE", "1 día", "2 días", "14 días"], [[n] + [cell(f"plazo|{k}|14:00", m) for k in (0, 1, 2, 14)] for n, m in M], [X0, .46, .61, .76, X1], size=8.4)
    yy = para(g, yy - .004, ["En 14 días cada trade arriesga una décima parte, por eso los números son más chicos. Los días de evento rinden cerca de cero", "en 0DTE a las 14h, justo cuando sale el FOMC, pero son 111 días y no se distingue del azar."], size=8.8)
    head(g, yy - .016, "Tamaño con USD 100.000", "1% en riesgo son USD 1.000 por trade. Valores de 2026, medianas.")
    q6 = t[t.entry >= "2026-01-01"]; r_ = []
    for n, k, z in (("0DTE, alas de 5 puntos", "ala|5 puntos|14:00", 1), ("0DTE, alas de 10 puntos", "ala|10 puntos|14:00", 1), ("0DTE, alas de 0,5%", "ala|0,5%|14:00", 1), ("0DTE, 15 / 5 delta", "plazo|0|14:00", 1), ("2 días, 15 / 5 delta (0,5% cada uno)", "plazo|2|14:00", .5)):
        u = q6[q6.k == k]; ml = u.max_loss.median() * 100; r_.append([n, f"{u.premium.median()*100:,.0f}".replace(",", "."), f"{ml:,.0f}".replace(",", "."), es(1000 * z / (ml + 2.6), 2)]); print(r_[-1])
    yy = table(g, yy - .058, ["", "Crédito por contrato, USD", "Pérdida máx. por contrato, USD", "Contratos SPX"], r_, [X0, .56, .80, X1], size=8.4)
    para(g, yy - .002, ["El backtest usa fracciones. Con USD 100.000, solo las alas de 5 y 10 puntos entran en contratos enteros de SPX.", "Para el resto hace falta XSP (una décima parte) o una cuenta más grande."], size=8.8)
    pdf.savefig(g); pdf.infodict()["Title"] = "Condors del S&P 2023-2026: GEX, régimen y plazos"
