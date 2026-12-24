"""LaTeX fragments of the desk playbook and Sortino cells of the report. Args: filter_study-v1.py arguments plus PLAYBOOK.pkl OUT_DIR"""
import importlib.util as u, pickle, sys
import numpy as np, pandas as pd
from optbt.structures import portfolio as PF
from optbt.structures.market import MarketData
O = sys.argv.pop(); pk = sys.argv.pop(); m = u.spec_from_file_location("f", "examples/rv/filter_study-v1.py"); f = u.module_from_spec(m); m.loader.exec_module(f)
P = pickle.load(open(pk, "rb")); T, days = P["T"], P["days"]; M = MarketData(sys.argv[2]); D, ST, G = f.D, f.ST, f.G; NAV, K = 1e6, 3
so = lambda x: (lambda y: (round(y.mean() / y.std() * 252 ** .5, 2), round(y.mean() / np.sqrt((np.minimum(y, 0) ** 2).mean()) * 252 ** .5, 2)))(x.fillna(0))
R = {h: G[("condor", f"{h}:00", 0)].r.reindex(D) for h in range(10, 16)}
for n, q, H in (("off", ST.hmm == 1, ([14], [14, 15])), ("low", ST.rich == 0, ([11], [12], [13], [11, 12, 13])), ("all", pd.Series(True, D), ([14], [11, 12, 13, 14, 15]))):
    for h in H: print(n, h, "sharpe, sortino", so(pd.concat([R[a] for a in h], axis=1).mean(axis=1).where(q)))
print("dias por celda %"); print((100 * pd.crosstab(ST.rich, [ST.hmm, ST.gex >= 1], normalize="all")).round(0).to_string())
us = lambda x: ("$-$" if x < 0 else "+") + "\\$" + f"{abs(round(x)):,}"
def tick(d):
    q = T[T.entry == d].sort_values(["entry_m", "dte"]); out = []
    for t in q.itertuples():
        L = [(float(a[:2]), a[2], a[3:]) for a in t.legs.split()]; hed = "strangle" in t.leg; e = t.n if t.n >= 1 else 10 * t.n; pr = "SPX" if t.n >= 1 else "XSP"; n = max(int(e + (.5 if hed else 1e-9)), 1); eq = n if pr == "SPX" else n / 10
        fee0 = .0065 * len(L); usd = (t.points + fee0) * 100 * eq - .65 * len(L) * n; dv = 1
        k = lambda s, ty: next(float(x) / dv for q_, ty_, x in L if q_ == s and ty_ == ty); g = lambda x: f"{x:g}"
        st = f"Buy {g(k(1, 'P'))} put, {g(k(1, 'C'))} call" if hed else f"Sell {g(k(-1, 'P'))} put, {g(k(-1, 'C'))} call; buy {g(k(1, 'P'))} put, {g(k(1, 'C'))} call"
        why = "IV/RV high" if hed else "IV/RV low" if "iv-rv" in t.leg else "Risk-off" if "risk-off" in t.leg else "Risk-on, GEX not low" if t.dte < 10 else "GEX not low"
        out.append(dict(h=f"{(t.entry_m + 570) // 60}:{(t.entry_m + 570) % 60:02d}", st=st, what=("Buy strangle" if hed else "Sell condor") + (", 0DTE" if t.dte == 0 else ", 2-day" if t.dte < 10 else ", 14-day"), n=n, pr=pr, px=abs(t.premium) / dv, cash=(1 if t.premium > 0 else -1) * abs(t.premium) * 100 * eq, risk=(t.max_loss * 100 * eq) if not hed else t.premium * -100 * eq, usd=usd, why=why, ex=t.exit))
    return out
def rd(d): c = days[days.get_loc(pd.Timestamp(d)) - 1]; r = PF.plan(M, str(c.date()))["readings"]; return c, r
def ticket(d, fn):
    L = [f"{o['h']} & {o['what']} & {o['st']} & {o['n']} {o['pr']} & {o['px']:.2f} & \\${o['risk']:,.0f} & {us(o['usd'])}\\\\" for o in tick(d)]; open(f"{O}/{fn}.tex", "w").write("\n".join(L)); print(d, rd(d)[0].date(), {k: (v["state"], round(v["value"])) for k, v in rd(d)[1].items()}, "total", round(sum(o["usd"] for o in tick(d)))); print("\n".join(L))
ticket("2026-11-23", "t1"); ticket("2024-12-18", "t2"); ticket("2026-11-20", "t3")
W = []
for d in pd.bdate_range("2026-11-02", "2026-11-06"):
    c, r = rd(d); t = tick(d); od = []
    for k in ("Buy strangle, 0DTE", "Sell condor, 0DTE", "Sell condor, 2-day", "Sell condor, 14-day"):
        h = [o["h"] for o in t if o["what"] == k]
        if h: od.append(f"{k.replace(', ', ' ')} at {', '.join(h)}")
    W.append(f"{d:%a %-d Nov} & {r['hmm']['state'].capitalize()} & {r['gex']['state'].capitalize()} ({r['gex']['value']:.0f}) & {r['ivrv']['state'].capitalize()} ({r['ivrv']['value']:.0f}) & {'; '.join(od) or 'No orders'} & {us(sum(o['usd'] for o in t)) if t else '--'}\\\\")
open(f"{O}/week.tex", "w").write("\n".join(W)); print("\n".join(W))
a = pd.DataFrame([dict(k=o["what"], n=o["n"] if o["pr"] == "SPX" else o["n"] / 10, pr=o["pr"]) for d in days[-250:] for o in tick(d)]); print(a.groupby("k").n.describe().round(1).to_string()); y = T.groupby("entry").size().reindex(days).fillna(0); print("ordenes/dia", y.mean().round(1), "sin", round(100 * (y == 0).mean()))
