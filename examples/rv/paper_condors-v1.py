"""Paper follow-up of the two frozen SPX condors (0DTE and 2-day; 15 delta sold, 5 delta bought, 14:00 New York, held to expiry, mid, $0.65 a contract).
Both are recorded every session; the regime and GEX states are applied from signals.json, always the last one dated before the entry. Standard library only.
Prices: Yahoo option chain, 15 minutes delayed, so run it from 14:15 New York. Nothing is sent to a broker.
Usage: python paper_condors-v1.py DIR [--test]     DIR holds state.json and signals.json; --test prints the trades of this moment and saves nothing"""
import http.cookiejar
import json
import math
import sys
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

NY, FEE = ZoneInfo("America/New_York"), 0.65
op = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar()))
op.addheaders = [("User-Agent", "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36")]
get = lambda u: op.open(u, timeout=30).read().decode()
N = lambda x: .5 * (1 + math.erf(x / 2 ** .5))


def chain(crumb, exp=None):
    q = dict(crumb=crumb, **({"date": exp} if exp else {}))
    return json.loads(get("https://query1.finance.yahoo.com/v7/finance/options/%5ESPX?" + urllib.parse.urlencode(q)))["optionChain"]["result"][0]


def black(F, K, s, call):
    a = math.log(F / K) / s + s / 2
    return F * N(a) - K * N(a - s) if call else K * N(s - a) - F * N(-a)


def delta(F, K, mid, call):
    lo, hi = 1e-5, 2.0
    for _ in range(60):
        m = (lo + hi) / 2
        lo, hi = (m, hi) if black(F, K, m, call) < mid else (lo, m)
    a = math.log(F / K) / lo + lo / 2
    return N(a) if call else N(-a)


def condor(o):
    """legs, credit and max loss from one expiry; only two-sided quotes of the PM-settled SPXW"""
    Q = {t: {x["strike"]: (x["bid"], x["ask"]) for x in o[k] if x["contractSymbol"].startswith("SPXW") and x.get("bid", 0) > 0 and x.get("ask", 0) >= x["bid"]} for t, k in (("P", "puts"), ("C", "calls"))}
    M = {t: {k: sum(v) / 2 for k, v in d.items()} for t, d in Q.items()}
    both = sorted(set(M["P"]) & set(M["C"]), key=lambda k: abs(M["C"][k] - M["P"][k]))[:5]
    if len(both) < 5: return None
    F = sorted(k + M["C"][k] - M["P"][k] for k in both)[2]
    legs = {}
    for t in "PC":
        D = {k: delta(F, k, m, t == "C") for k, m in M[t].items() if (k > F) == (t == "C") and k != F}
        if not D: return None
        for n, x in (("s", .15), ("l", .05)): legs[n + t] = min(D, key=lambda k: abs(D[k] - x))
        if abs(D[legs["s" + t]] - .15) > .06 or legs["s" + t] == legs["l" + t]: return None
    c = sum(M[t][legs["s" + t]] - M[t][legs["l" + t]] for t in "PC")
    w = max(legs["sP"] - legs["lP"], legs["lC"] - legs["sC"])
    return dict(legs=legs, credit=round(c, 3), half_spread=round(sum((Q[k[1]][v][1] - Q[k[1]][v][0]) / 2 for k, v in legs.items()), 3), forward=round(F, 2), max_loss=round((w - c) * 100 + 4 * FEE, 2))


def settle(t, S):
    g, i = t["legs"], lambda k, c: max(S - k, 0) if c else max(k - S, 0)
    v = i(g["sP"], 0) - i(g["lP"], 0) + i(g["sC"], 1) - i(g["lC"], 1)
    t.update(close=round(S, 2), pnl=round((t["credit"] - v) * 100 - 4 * FEE, 2)); t["r"] = round(t["pnl"] / t["max_loss"], 5)


def before(sig, d):
    k = [x for x in sig if x < d]
    k = max(k) if k else None
    return (sig[k], k) if k and (datetime.fromisoformat(d) - datetime.fromisoformat(k)).days <= 5 else (None, None)      # older than a long weekend: not usable


def main(folder, test=False):
    p = Path(folder); st = json.loads((p / "state.json").read_text()) if (p / "state.json").exists() else dict(trades=[], log=[])
    sg = json.loads((p / "signals.json").read_text()) if (p / "signals.json").exists() else dict(riskoff={}, gex={})
    now = datetime.now(NY); today = str(now.date())
    r = json.loads(get("https://query1.finance.yahoo.com/v8/finance/chart/%5EGSPC?range=3mo&interval=1d"))["chart"]["result"][0]
    C = {str(datetime.fromtimestamp(t, NY).date()): c for t, c in zip(r["timestamp"], r["indicators"]["quote"][0]["close"]) if c}
    if now.hour < 17: C.pop(today, None)                                                                  # the session is not over
    for t in st["trades"]:
        if t.get("r") is None and t["expiry"] in C: settle(t, C[t["expiry"]])
    try: op.open("https://fc.yahoo.com", timeout=20)
    except Exception: pass                                                                                # answers 404 but sets the cookie
    cr = get("https://query1.finance.yahoo.com/v1/test/getcrumb")
    a = chain(cr); qt = datetime.fromtimestamp(a["quote"]["regularMarketTime"], NY); note = "ok"
    if not test and not (str(qt.date()) == today and 13 * 60 + 55 <= qt.hour * 60 + qt.minute <= 14 * 60 + 45): note = f"sin trade: ultimo precio {qt:%Y-%m-%d %H:%M} NY, fuera de 13:55-14:45"
    elif not test and any(t["entry"] == today for t in st["trades"]): note = "ya estaba registrado"
    else:
        E = {(datetime.fromtimestamp(e, timezone.utc).date() - now.date()).days: e for e in a["expirationDates"]}
        two = [d for d in E if 2 <= d <= 5]
        for nm, d in (("0DTE", 0 if 0 in E else None), ("2 dias", min(two) if two else None)):
            x = condor(chain(cr, E[d])["options"][0]) if d is not None else None
            if x is None: note = f"{nm}: no se pudo armar"; continue
            x = dict(kind=nm, entry=today, quote_time=f"{qt:%H:%M}", expiry=str(now.date() + timedelta(days=d)), spot=a["quote"]["regularMarketPrice"], **x)
            print(json.dumps(x)); st["trades"].append(x)
    for t in st["trades"]:                                                                                # which of the two the combination takes
        (ro, _), (gx, _) = before(sg["riskoff"], t["entry"]), before(sg["gex"], t["entry"])
        t["comb"] = None if ro is None or (not ro and gx is None) else (t["kind"] == "0DTE") if ro else (t["kind"] == "2 dias" and gx >= 1 / 3)
    st["log"] = (st["log"] + [dict(run=f"{now:%Y-%m-%d %H:%M}", note=note)])[-400:]
    print(note)
    if not test: (p / "state.json").write_text(json.dumps(st, indent=1))
    return st


if __name__ == "__main__": main(sys.argv[1], "--test" in sys.argv)
