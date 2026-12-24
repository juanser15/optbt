"""Numbers of the report v3 and the desk playbook: the ladder of rules with Sortino, and what the rules ordered and made day by day. Args: MARKET FIRST_RUNS SPLIT_RUNS FULL_RUNS OUT"""
import pickle, sys
import numpy as np, pandas as pd
from optbt.structures import portfolio as PF
from optbt.structures.market import MarketData
mk, a0, a1, a2, o = sys.argv[1:6]; S, M = PF.Assets(mk), MarketData(mk); pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 60)
g = lambda b, n: (n, pd.read_parquet(f"{b}/{n}-v1/daily.parquet").ret, pd.read_parquet(f"{b}/{n}-v1/trades.parquet"))
r0, two, f = g(a0, "combo-0dte-risk-off"), g(a2, "combo-2-day-risk-on"), g(a2, "combo-14-day-gex"); sp = [g(a1, f"combo-0dte-risk-off-{h}h") for h in (14, 15)]; iv = [g(a1, f"combo-0dte-iv-rv-{h}h") for h in (11, 12, 13)]
he = [g(a2, f"combo-hedge-strangle-{h}h") for h in (10, 11)]; spc = [g(a2, f"combo-0dte-risk-off-{h}h-cap") for h in (14, 15)]; ivc = [g(a2, f"combo-0dte-iv-rv-{h}h-cap") for h in (11, 12, 13)]
X = {"First Combo": [r0, two], "+ 14-day": [r0, two, f], "+ IV/RV low": [r0, two, f] + iv, "+ split hours": sp + [two, f] + iv, "+ strangle": sp + [two, f] + iv + he, "+ cap": spc + [two, f] + ivc + he}; out = {}
for w, k in ((0, 1), (.25, 3), (.5, 5)):
    for n, L in X.items():
        r = PF.combine(S, M, [(a, x, k, t) for a, x, t in L], dict(risk="SPY", safe="IEF", on=w, off=0, signal="file:regime", op=">", value=.5), ["SPY"], end="2026-12-04"); y = r["rows"][0 if w else 2]; out[(w, k, n)] = dict(y, dates=r["dates"]); out["SPY"] = r["rows"][3]
        print(w, k, n, y["trades"], *[round(100 * y[q], 1) if q not in ("sharpe", "sortino") else round(y[q], 2) for q in ("cagr", "sharpe", "sortino", "vol", "max_dd", "worst")], {a: round(100 * v, 1) for a, v in y["years"].items()})
print("SPY", {q: round(float(out["SPY"][q]), 3) for q in ("cagr", "sharpe", "sortino", "vol", "max_dd", "worst")})
T = pd.concat([t.assign(leg=n) for n, _, t in X["+ cap"]]); T["entry"] = pd.to_datetime(T.entry); T["exit"] = pd.to_datetime(T.exit); days = he[0][1].index
NAV, K = 1e6, 3; T["n_exact"] = np.where(T.leg.str.contains("strangle"), NAV * K * .18 / (100 * T.spot), np.nan)
z = {"0dte-iv": 1 / 3, "0dte-risk": .5, "2-day": .5, "14-day": .2}; both = set(T[T.leg.str.contains("iv-rv")].entry) & set(T[T.leg.str.contains("risk-off")].entry)
def cn(t):
    if "strangle" in t.leg: return t.n_exact
    s = next(v for k, v in z.items() if k in t.leg) * (.75 if t.entry in both and "0dte" in t.leg else 1); return NAV * K * s / 100 / (100 * t.max_loss + 2.6)
T["n"] = [cn(t) for t in T.itertuples()]; T["usd"] = T.points * 100 * T.n; A = []
for d in days[-25:]:
    c = days[days.get_loc(d) - 1]; p = PF.plan(M, str(c.date()), NAV, K); q = T[T.entry == d]; R = p["readings"]
    print(d.date(), {k: (v["state"], round(v["value"])) for k, v in R.items()}, [(o["time"], o["side"], o["dte"]) for o in p["orders"]], "| hechos", [(t.leg.replace("combo-", ""), t.legs, round(t.premium, 2), round(t.max_loss, 1), round(t.n, 2), round(t.points, 2), round(t.usd), str(t.exit.date())) for t in q.itertuples()])
P = T.groupby("entry").usd.sum().reindex(days).fillna(0); print("n contratos medio", T.groupby("leg").n.median().round(2).to_dict()); pickle.dump(dict(out=out, T=T, days=days), open(o, "wb"))
ok = all(sorted((o_["time"], o_["dte"]) for o_ in PF.plan(M, str(days[i - 1].date()))["orders"]) == sorted((f"{(t.entry_m + 570) // 60}:{(t.entry_m + 570) % 60:02d}", {0: 0, 2: 2}.get(2 if "2-day" in t.leg else 14 if "14-day" in t.leg else 0, 14)) for t in T[T.entry == days[i]].itertuples()) for i in range(1, len(days))); n = sum(sorted((o_["time"], o_["dte"]) for o_ in PF.plan(M, str(days[i - 1].date()))["orders"]) != sorted((f"{(t.entry_m + 570) // 60}:{(t.entry_m + 570) % 60:02d}", 2 if "2-day" in t.leg else 14 if "14-day" in t.leg else 0) for t in T[T.entry == days[i]].itertuples()) for i in range(1, len(days))); print("dias en que las ordenes y el backtest difieren", n, "de", len(days) - 1)
