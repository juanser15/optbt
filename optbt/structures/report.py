"""Two-page A4 PDF of a run (vector, static): result, comparison with other runs, what drove it, and a short conclusion written from the numbers."""
from __future__ import annotations

import io
import textwrap

import numpy as np
import pandas as pd

BLUE, INK, MUTED, LINE = "#1f5fa8", "#1b2430", "#6b7684", "#d9dee4"
W, H, X0, X1 = 8.27, 11.69, .075, .925
T = dict(
    es=dict(run="Corrida", per="Período", data="Datos", eq="Retorno acumulado", dd="Caída desde el máximo", yr="Retorno por año", hist="Resultado de cada trade, % de la cuenta", why="Puntos promedio según cómo cerró",
            ev="Puntos promedio según evento", worst="Los 5 peores trades", cmp="Comparación", concl="Conclusión", how="Cómo se midió", trades="Trades", vol="Volatilidad", mdd="Caída máx.", skew="Asimetría", win="Aciertos", pts="Puntos prom.",
            entry="Entrada", legs="Patas", move="Mov. spot", prem="Prima", points="Puntos", ret="Retorno", exit="Salida", page="Página", full="Todos", ex="Sin los 5 peores", strat="Estrategia",
            whys={"expiry": "vencimiento", "stop": "stop", "take profit": "take profit", "touch": "toque", "time": "horario"}, evs={"all": "todos", "jobs": "empleo", "chair": "presid. Fed", "no event": "sin evento"},
            src=dict(hour="trades por hora, con curva de vol ajustada", quotes="bid/ask real cada hora (Cboe)", minute="bid/ask real por minuto"), days="ruedas"),
    en=dict(run="Run", per="Period", data="Data", eq="Cumulative return", dd="Drawdown", yr="Return by year", hist="Result of each trade, % of the account", why="Average points by type of exit", ev="Average points by event",
            worst="The 5 worst trades", cmp="Comparison", concl="Conclusion", how="How it was measured", trades="Trades", vol="Volatility", mdd="Max drawdown", skew="Skew", win="Win rate", pts="Avg points", entry="Entry", legs="Legs",
            move="Spot move", prem="Premium", points="Points", ret="Return", exit="Exit", page="Page", full="All trades", ex="Without the 5 worst", strat="Strategy", whys={}, evs={},
            src=dict(hour="hourly trades with a fitted vol curve", quotes="real hourly bid/ask (Cboe)", minute="real 1-minute bid/ask"), days="sessions"))


def num(x, d=2, lang="es", pct=False):
    if x is None or x != x:
        return "–"
    s = f"{x * 100 if pct else x:,.{d}f}"
    if float(s.replace(",", "")) == 0:
        s = s.replace("-", "")
    if lang == "es":
        s = s.replace(",", "·").replace(".", ",").replace("·", ".")
    return s.replace("-", "−") + ("%" if pct else "")


def describe(q, lang):
    """the request in plain words"""
    s, es = q["spec"], lang == "es"
    n = lambda x, d=2: num(float(x), d, lang).rstrip("0").rstrip("," if es else ".") if float(x) % 1 else num(float(x), 0, lang)
    by = dict(delta="delta", pct="% del spot" if es else "% from spot", points="puntos del spot" if es else "points from spot", offset="puntos de la pata" if es else "points from leg", offset_pct="% de la pata" if es else "% from leg")
    L = []
    for l in s.get("legs", []):
        k = f"{n(float(l['value']) * 100)} delta" if l["by"] == "delta" else f"{n(l['value'])}{'' if by[l['by']][0] == '%' else ' '}{by[l['by']]}" + (f" {l['ref']}" if l["by"].startswith("offset") else "")
        L.append(f"{num(float(l['qty']), 0, lang) if float(l['qty']) < 0 else '+' + n(l['qty'])} {'put' if l['type'] == 'P' else 'call'} {k}")
    d, e, x, f, z, h = (s.get(k) or {} for k in ("dte", "entry", "exit", "fills", "size", "hedge"))
    o = [("; ".join(L))]
    tg = int(float(d.get("target") or 0))
    dn = ["lun", "mar", "mié", "jue", "vie"] if es else ["Mon", "Tue", "Wed", "Thu", "Fri"]
    w = [dn[int(i)] for i in e.get("weekdays") or []]
    o.append((f"entra {e.get('time', '10:00')} NY" if es else f"entry {e.get('time', '10:00')} NY") + (f" ({', '.join(w)})" if w else "") + ", " + (("vence el mismo día" if es else "same-day expiry") if tg == 0 else (f"{tg} días al vencimiento" if es else f"{tg} days to expiry")))
    r = []
    if float(x.get("take_profit") or 0): r.append(f"take profit {n(x['take_profit'])}x")
    if float(x.get("stop_loss") or 0): r.append(f"stop {n(x['stop_loss'])}x")
    if x.get("touch"): r.append("cierra si toca un strike vendido" if es else "closes on a touch of a sold strike")
    if x.get("mode") == "time": r.append(("cierra " if es else "closes ") + str(x.get("time")) + ((f" con {x.get('dte')} días" if es else f" with {x.get('dte')} days left") if float(x.get("dte") or 0) else ""))
    o.append(", ".join(r) or ("se mantiene hasta el vencimiento" if es else "held to expiry"))
    if s.get("filters"):
        from optbt.structures.spec import FILTERS
        nm = dict(vix="VIX", vix_rank="percentil del VIX", vix_ts="VIX/VIX3M", rv="vol realizada", vix_rv="VIX menos vol realizada", trend="S&P contra su promedio %", ret="retorno del S&P %", dd="caída desde el máximo %") if es else {k: v["label"] for k, v in FILTERS.items()}
        o.append(("solo si " if es else "only if ") + (" y " if es else " and ").join(f"{nm.get(i['var'], i['var'])}{' ' + str(i['n']) + 'd' if i.get('n') else ''} {i['op']} {n(i['value'])}" for i in s["filters"]))
    if h.get("mode", "none") != "none":
        o.append(("delta hedge " if es else "delta hedge ") + dict(interval=(f"cada {h.get('every')} min" if es else f"every {h.get('every')} min"), daily=(f"diario {h.get('time')}" if es else f"daily {h.get('time')}"), band=(f"banda ±{n(h.get('band', .05))}" if es else f"band ±{n(h.get('band', .05))}"))[h["mode"]])
    sk = s.get("skip") or {}
    if sk.get("events"): o.append(("evita " if es else "skips ") + ", ".join(sk["events"]))
    if float(e.get("min_credit") or 0): o.append(("crédito mínimo " if es else "minimum credit ") + n(e["min_credit"]))
    if float(e.get("min_credit_pct") or 0): o.append((f"crédito mínimo {n(e['min_credit_pct'])}% del ancho" if es else f"minimum credit {n(e['min_credit_pct'])}% of width"))
    sf = float(f.get("spread_frac") or 0)
    o.append((("a mid" if es else "at mid") if sf == 0 else (f"paga {n(sf * 100)}% del medio spread" if es else f"pays {n(sf * 100)}% of the half-spread")) + f", ${n(f.get('commission') if f.get('commission') not in (None, '') else .65)} " + ("por contrato" if es else "a contract"))
    k = z.get("kind", "max_loss")
    o.append(f"{n(z.get('value', 1))}" + ({"max_loss": "% de la cuenta en riesgo por trade", "notional": "% de la cuenta en nocional", "contracts": " contratos"} if es else {"max_loss": "% of the account at risk per trade", "notional": "% of the account in notional", "contracts": " contracts"})[k])
    return o


def conclusion(R, lang):
    """three to five short sentences, each one a fact of the run"""
    es, r = lang == "es", R[0]
    s, x = r["summary"], r["ex"]
    p, n = (lambda v, d=1: num(v, d, lang, True)), (lambda v, d=2: num(v, d, lang))
    c, sh = s["cagr"], s["sharpe"] or 0
    ret = np.diff(np.r_[1, 1 + np.array(r["curve"]["eq"])]) / np.r_[1, 1 + np.array(r["curve"]["eq"])][:-1]
    h = len(ret) // 2
    f = lambda a: a.mean() / a.std(ddof=1) * 252 ** .5 if len(a) > 2 and a.std() > 0 else np.nan
    a, b = f(ret[:h]), f(ret[h:])
    o = []
    if es:
        o.append(f"La estrategia {'ganó' if c > 0 else 'perdió'} {p(abs(c))} anual en {s['trades']} trades, con Sharpe {n(sh)} y una caída máxima de {p(abs(s['max_dd']))}.")
        o.append(f"Primera mitad del período: Sharpe {n(a)}; segunda: {n(b)}. " + ("Las dos son positivas." if min(a, b) > 0 else "Las dos son negativas." if max(a, b) < 0 else "Los signos no coinciden: el resultado depende del período."))
        if r["drop"]: o.append(f"Sin los {r['drop']} peores trades el retorno sería {p(x['cagr'])} anual" + ("; unas pocas pérdidas explican el resultado." if (x["cagr"] > 0) != (c > 0) else "."))
    else:
        o.append(f"The strategy {'made' if c > 0 else 'lost'} {p(abs(c))} a year over {s['trades']} trades, with a Sharpe of {n(sh)} and a maximum drawdown of {p(abs(s['max_dd']))}.")
        o.append(f"First half of the period: Sharpe {n(a)}; second half: {n(b)}. " + ("Both are positive." if min(a, b) > 0 else "Both are negative." if max(a, b) < 0 else "The signs differ: the result depends on the period."))
        if r["drop"]: o.append(f"Without the {r['drop']} worst trades the return would be {p(x['cagr'])} a year" + ("; a few losses explain the result." if (x["cagr"] > 0) != (c > 0) else "."))
    if len(R) > 1:
        q = max(R, key=lambda z: z["summary"]["sharpe"] if z["summary"]["sharpe"] is not None else -99)
        o.append((f"De las {len(R)} corridas comparadas, el mejor Sharpe es el de {q['request'].get('name') or q['id']} ({n(q['summary']['sharpe'])})." if es else f"Of the {len(R)} runs compared, {q['request'].get('name') or q['id']} has the best Sharpe ({n(q['summary']['sharpe'])})."))
    if s["days"] < 252 or s["trades"] < 100:
        o.append(f"La muestra es corta ({s['days']} ruedas, {s['trades']} trades): sirve como indicio, no como prueba." if es else f"The sample is short ({s['days']} sessions, {s['trades']} trades): an indication, not proof.")
    return " ".join(o)


def build(R, lang="es") -> bytes:
    """R: results of StructWorkspace.result, the main run first -> PDF bytes"""
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.figure import Figure
    lang = lang if lang in T else "es"
    t, r = T[lang], R[0]
    s, q = r["summary"], r["request"]
    rc = {"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"], "pdf.fonttype": 42, "font.size": 8.5, "text.color": INK, "axes.edgecolor": LINE, "axes.labelcolor": MUTED,
          "xtick.color": MUTED, "ytick.color": MUTED, "axes.linewidth": .7, "axes.unicode_minus": True}
    P = lambda v, d=1: num(v, d, lang, True)
    N = lambda v, d=2: num(v, d, lang)
    D = pd.to_datetime(r["dates"])
    buf = io.BytesIO()
    src, kind = s["source"].split(":")[1], s["source"].split(":")[0]
    name = "S&P 500 (SPX)" if src in ("SPXW", "SPX") else src

    def page(no):
        g = Figure((W, H), facecolor="white")
        g.text(X0, .962, "optbt", size=9, weight="bold", color=BLUE)
        g.text(X1, .962, f"{t['page']} {no}/2", size=8, color=MUTED, ha="right")
        g.add_artist(matplotlib.lines.Line2D([X0, X1], [.953, .953], color=LINE, lw=.8))
        return g

    def wrap(g, x, y, txt, width, size=8.5, lead=1.42, **k):
        rd = g.canvas.get_renderer() if hasattr(g.canvas, "get_renderer") else None
        if rd is None:
            from matplotlib.backends.backend_agg import FigureCanvasAgg
            rd = FigureCanvasAgg(g).get_renderer()
        a = g.text(0, 0, "", size=size, **k)
        out, cur = [], ""
        for w in txt.split():
            a.set_text((cur + " " + w).strip())
            if a.get_window_extent(rd).width / g.dpi / W > width and cur:
                out.append(cur); cur = w
            else:
                cur = (cur + " " + w).strip()
        out.append(cur)
        a.remove()
        for i in out:
            g.text(x, y, i, size=size, va="top", **k)
            y -= size * lead / 72 / H
        return y

    def head(g, y, txt, x=X0):
        g.text(x, y, txt, size=10, weight="bold", va="top")

    def ax(g, x, y, w, h, fmt=None, grid="y"):
        a = g.add_axes([x, y, w, h])
        for k in ("top", "right", "left"):
            a.spines[k].set_visible(False)
        a.tick_params(length=0, labelsize=7.5)
        a.grid(axis=grid, color="#edf0f3", lw=.7)
        a.set_axisbelow(True)
        if fmt:
            (a.yaxis if grid == "y" else a.xaxis).set_major_formatter(matplotlib.ticker.FuncFormatter(fmt))
        return a

    def pc(v, _=None):
        return P(v, 0 if abs(v * 100 - round(v * 100)) < 1e-6 else 1)

    def table(g, y, cols, rows, xs, al, size=8, bold=()):
        for x, c, k in zip(xs, cols, al):
            g.text(x, y, c, size=7.5, color=MUTED, ha=k, va="top")
        y -= .0165
        for i, w in enumerate(rows):
            g.add_artist(matplotlib.lines.Line2D([X0, X1], [y + .0035, y + .0035], color="#edf0f3", lw=.7))
            for x, c, k in zip(xs, w, al):
                g.text(x, y, c, size=size, ha=k, va="top", weight="bold" if i in bold else "normal")
            y -= .0168
        return y

    with matplotlib.rc_context(rc), PdfPages(buf) as pdf:
        import matplotlib.lines  # noqa: F401
        import matplotlib.ticker  # noqa: F401
        g = page(1)
        y = .938
        g.text(X0, y, f"{q.get('name') or r['id']}", size=17, weight="bold", va="top")
        g.text(X0, y - .027, f"{name}  ·  {s['start']} – {s['end']}  ·  {s['days']} {t['days']}  ·  {t['src'].get(kind, kind)}", size=8.5, color=MUTED, va="top")
        y = wrap(g, X0, y - .049, f"{t['strat']}: " + ". ".join(i[:1].upper() + i[1:] for i in describe(q, lang)) + ".", X1 - X0, color=INK)
        y -= .012
        K = [("CAGR", P(s["cagr"])), ("Sharpe", N(s["sharpe"])), ("Sortino", N(s.get("sortino"))), (t["vol"], P(s["vol"])), (t["mdd"], P(s["max_dd"])), (t["trades"], f"{s['trades']}"), (t["skew"], N(s["skew"])), (t["win"], P(s["win"], 0)), (t["pts"], N(s["avg_points"]))]
        g.add_artist(matplotlib.lines.Line2D([X0, X1], [y + .004, y + .004], color=LINE, lw=.8))
        for i, (a, b) in enumerate(K):
            x = X0 + i * (X1 - X0) / len(K)
            g.text(x, y - .006, a, size=7.5, color=MUTED, va="top")
            g.text(x, y - .021, b, size=13, weight="bold", va="top")
        y -= .049
        g.add_artist(matplotlib.lines.Line2D([X0, X1], [y, y], color=LINE, lw=.8))
        y -= .014
        cy = .06 + .0125 * 5                                              # the conclusion sits at the bottom
        cmp_h = .035 + .0168 * (len(R) + 1) if len(R) > 1 else .0
        top, bot = y - .012, cy + .055 + cmp_h
        hh = top - bot
        head(g, y, t["eq"])
        a = ax(g, X0 + .045, bot + hh * .33, X1 - X0 - .225, hh * .60, pc)
        a.axhline(0, color="#aab2bc", lw=.8)
        wk = len(D) > 500                                                # long histories: one point a week reads better than daily noise

        def line(d, v):
            z = pd.Series(v, pd.to_datetime(d))
            return z.groupby(pd.Grouper(freq="W")).last().dropna() if wk else z
        nm = [o["request"].get("name") or o["id"] for o in R]
        nm = [o["id"] if nm.count(k) > 1 else k for k, o in zip(nm, R)]
        L = [(k, line(o["dates"], o["curve"]["eq"])) for k, o in zip(nm, R)]
        if len(R) == 1 and r["drop"]:
            L.append((t["ex"], line(r["dates"], r["curve_ex"]["eq"])))
        ends = []
        for i, (k, z) in list(enumerate(L))[::-1]:
            c = [BLUE, INK, "#a7afb9", "#9dbbdc", "#6b7684"][i] if len(R) > 1 or i == 0 else "#a7afb9"
            a.plot(z.index, z, color=c, lw=2.1 if i == 0 else 1.3, zorder=9 - i, solid_joinstyle="round", solid_capstyle="round")
            ends.append((z.iloc[-1], k, c, i))
        lo, hi = a.get_ylim()
        yy, room = -1e9, (hi - lo) * .058
        for v, k, c, i in sorted(ends):
            yy = max(v, yy + room)
            k = textwrap.wrap(k, 24)
            k = k[0] + ("…" if len(k) > 1 else "")
            a.annotate(k, (1, yy), xytext=(1.012, yy), xycoords=("axes fraction", "data"), textcoords=("axes fraction", "data"), color="#6f93bb" if c == "#9dbbdc" else c, size=8, va="center", weight="bold" if i == 0 else "normal", annotation_clip=False)
        a.margins(x=.005)
        a.tick_params(labelbottom=False)
        b = ax(g, X0 + .045, bot, X1 - X0 - .225, hh * .24, pc)
        b.fill_between(D, r["curve"]["dd"], 0, color=BLUE, alpha=.16, lw=0)
        b.plot(D, r["curve"]["dd"], color=BLUE, lw=.8)
        b.margins(x=.005)
        b.set_ylim(top=0)
        b.set_xlim(a.get_xlim())
        b.set_title(t["dd"], size=8, color=MUTED, loc="left", pad=4)
        for z in (a, b):
            lo = matplotlib.dates.AutoDateLocator(maxticks=9)
            z.xaxis.set_major_locator(lo)
            z.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: (lambda d: d.strftime("%Y") if len(r["dates"]) > 700 else d.strftime("%m/%Y"))(matplotlib.dates.num2date(v))))
        y = bot - .042
        if len(R) > 1:
            head(g, y, t["cmp"])
            y = table(g, y - .02, [t["run"], t["trades"], "CAGR", "Sharpe", "Sortino", t["vol"], t["mdd"], t["skew"], t["win"]],
                      [[k[:46]] + [f"{o['summary']['trades']}", P(o["summary"]["cagr"]), N(o["summary"]["sharpe"]), N(o["summary"].get("sortino")), P(o["summary"]["vol"]), P(o["summary"]["max_dd"]), N(o["summary"]["skew"]), P(o["summary"]["win"], 0)] for k, o in zip(nm, R)],
                      [X0, .42, .50, .57, .645, .72, .80, .87, X1], ["left"] + ["right"] * 8, bold=(0,))
        head(g, cy + .012, t["concl"])
        wrap(g, X0, cy - .008, conclusion(R, lang), X1 - X0, size=9)
        pdf.savefig(g)

        g = page(2)
        half = (X1 - X0 - .06) / 2
        y = .935
        head(g, y, t["yr"])
        a = ax(g, X0 + .045, y - .185, X1 - X0 - .045, .155, pc)
        Y = r["years"]
        a.bar([str(k["year"]) for k in Y], [k["ret"] for k in Y], width=.5 if len(Y) > 3 else .18, color=[BLUE if k["ret"] >= 0 else "#8a94a3" for k in Y])
        a.axhline(0, color="#aab2bc", lw=.8)
        m = max(abs(k["ret"]) for k in Y) or 1
        for i, k in enumerate(Y):
            a.annotate(P(k["ret"]) , (i, k["ret"]), xytext=(0, 3 if k["ret"] >= 0 else -3), textcoords="offset points", ha="center", va="bottom" if k["ret"] >= 0 else "top", size=7.2)
        a.set_ylim(min(0, min(k["ret"] for k in Y)) - .18 * m, max(0, max(k["ret"] for k in Y)) + .18 * m)
        if len(Y) <= 3:
            a.set_xlim(-1, max(len(Y), 2))
        y -= .225
        head(g, y, t["hist"])
        a = ax(g, X0 + .045, y - .165, half - .045, .135)
        v = np.array(r["hist"], float)
        e = np.histogram_bin_edges(v, bins=min(30, max(8, len(v) // 6)))
        for lo_, col in ((v[v < 0], "#8a94a3"), (v[v >= 0], BLUE)):
            a.hist(lo_, bins=e, color=col, rwidth=.92)
        a.axvline(0, color=INK, lw=.8)
        a.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5))
        a.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda z, _: N(z, 1) + "%"))
        x2 = X0 + half + .06
        head(g, y, t["why"], x2)

        def hbars(x, yy, w, h, lab, val, cnt):
            a = ax(g, x, yy, w, h, None, "x")
            k = np.arange(len(lab))[::-1] + max(0, 4 - len(lab)) / 2
            a.barh(k, val, height=.55, color=[BLUE if z >= 0 else "#8a94a3" for z in val])
            a.set_ylim(-.6, max(4, len(lab)) - .4)
            a.axvline(0, color="#aab2bc", lw=.8)
            a.set_yticks(k, [f"{i} ({n})" for i, n in zip(lab, cnt)])
            a.tick_params(axis="y", labelsize=7.8, labelcolor=INK)
            mx = max([abs(z) for z in val] + [1e-9])
            a.set_xlim(min(0, min(val)) - .28 * mx, max(0, max(val)) + .28 * mx)
            a.tick_params(labelbottom=False)
            for i, z in zip(k, val):
                a.annotate(N(z), (z, i), xytext=(4 if z >= 0 else -4, 0), textcoords="offset points", va="center", ha="left" if z >= 0 else "right", size=7.8)
        wy = sorted(r["why"], key=lambda z: -z["n"])
        hbars(x2 + .115, y - .165, half - .115, .135, [t["whys"].get(z["why"], z["why"]) for z in wy], [z["points"] for z in wy], [z["n"] for z in wy])
        y -= .215
        head(g, y, t["ev"])
        ev = [(k, z) for k, z in r["events"].items() if z.get("trades")]
        hbars(X0 + .13, y - .155, X1 - X0 - .13, .13, [t["evs"].get(k, k) for k, _ in ev], [z["avg_points"] for _, z in ev], [z["trades"] for _, z in ev])
        y -= .195
        head(g, y, t["worst"])
        wt = r["worst"][:5]
        y = table(g, y - .022, [t["entry"], t["legs"], t["move"], t["prem"], t["points"], t["ret"], t["exit"]],
                  [[z["entry"], z["legs"].replace("-", "−")[:62], N(z["move"], 0 if abs(z["spot"]) > 2000 else 2), N(z["premium"]), N(z["points"]), P(z["ret"], 2), t["whys"].get(z["why"], z["why"])] for z in wt],
                  [X0, X0 + .095, .60, .68, .755, .835, X1], ["left", "left"] + ["right"] * 5, size=7.8)
        y -= .012
        head(g, y, t["how"])
        es = lang == "es"
        tx = ["CAGR y Sharpe con 252 ruedas por año y sin restar tasa." if es else "CAGR and Sharpe use 252 sessions a year and subtract no cash rate.",
              "La cuenta se valúa a mid todos los días." if es else "The account is marked at mid every day.",
              "Los strikes se eligen con los precios de la hora de entrada; las salidas se detectan a mid y se ejecutan en la cotización siguiente." if es else "Strikes use the prices standing at the entry time; exits are detected at mid and filled at the next quote."]
        if kind in ("hour", "quotes"):
            tx.append("Las reglas se revisan una vez por hora, así que los stops del mismo día no son confiables." if es else "Rules are checked once an hour, so same-day stops are not reliable.")
        if src not in ("SPXW", "SPX"):
            tx.append("Opciones americanas: no se modela el ejercicio anticipado." if es else "American options: early exercise is not modelled.")
        wrap(g, X0, y - .021, " ".join(tx), X1 - X0, size=8, color=MUTED)
        pdf.savefig(g)
        pdf.infodict()["Title"] = str(q.get("name") or r["id"])
    return buf.getvalue()
