"""Test 3/4: same July-2013 SPY put spread under Mode A (Databento daily trade bars) and Mode C (CBOE 15:30 quotes)."""
import json, sys
import pandas as pd
from optbt.engine.bars import BarCosts, BarExecution, consolidate, EXECUTION_MODE

bars = consolidate(pd.read_parquet(sys.argv[1]))
bars = bars[bars.root == "SPY"]
close = pd.read_parquet("store/market/spy_close.parquet")["close"]; close.index = pd.to_datetime(close.index)
cb = pd.read_parquet("store/underlying=SPY/clock=daily/year=2013/part.parquet")
cb["day"] = cb.ts.dt.normalize(); cb["expiry"] = pd.to_datetime(cb.expiry)
EXP = pd.Timestamp("2013-07-20"); D0, D1 = pd.Timestamp("2013-06-03"), pd.Timestamp("2013-06-26")
S0 = float(close.loc[D0])                                   # independent spot known at D0 close
ks = sorted(bars[(bars.expiry == EXP) & (bars.type == "P")].strike.unique())
k_long = min(ks, key=lambda k: abs(k - S0)); k_short = min(ks, key=lambda k: abs(k - 0.95 * S0))
legs = [((EXP, "P", k_long), +1), ((EXP, "P", k_short), -1)]
costs = BarCosts()
ex = BarExecution(bars, costs)

def mode_a():
    cash, fills = 0.0, []
    for d, sgn in [(D0, 1), (D1, -1)]:
        for key, q in legs:
            f = ex.fill(key, d, sgn * q)
            if f is None: return dict(error=f"no bar fill for {key} after {d.date()}")
            cash -= 100 * f.qty * f.price + f.fee; fills.append(dict(leg=f"{key[1]}{key[2]:g}", decision=str(d.date()),
                                  fill_day=str(f.fill_day.date()), qty=f.qty, ref=f.ref, price=round(f.price, 4)))
    return dict(pnl=round(cash, 2), fills=fills)

def mode_c(price):
    cash, fills = 0.0, []
    days = sorted(cb.day.unique())
    for d, sgn in [(D0, 1), (D1, -1)]:
        fd = next(x for x in days if x > d)                 # same causal timing: next session's 15:30 quote
        for key, q in legs:
            r = cb[(cb.day == fd) & (cb.expiry == key[0]) & (cb.type == key[1]) & (cb.strike == key[2])].iloc[0]
            qty = sgn * q
            px = (r.ask if qty > 0 else r.bid) if price == "side" else (r.bid + r.ask) / 2
            cash -= 100 * qty * px + abs(qty) * costs.per_contract
            fills.append(dict(leg=f"{key[1]}{key[2]:g}", fill_day=str(fd.date()), qty=qty, bid=r.bid, ask=r.ask, price=px))
    return dict(pnl=round(cash, 2), fills=fills)

out = dict(strategy="long 1 SPY Jul-13 put near spot / short 1 put near 95% spot; enter 2013-06-03, exit 2013-06-26 (decisions)",
           spot_at_decision=S0, strikes=[k_long, k_short],
           mode_A={**mode_a(), "execution_mode": EXECUTION_MODE, "costs": costs.__dict__},
           mode_C_side={**mode_c("side"), "execution_mode": "C_quote_side_cboe_1530"},
           mode_C_mid={**mode_c("mid"), "execution_mode": "C_quote_mid_cboe_1530 (reference only, not executable)"})
print(json.dumps(out, indent=1, default=float))
json.dump(out, open("reports/databento/put-spread-modeA-vs-modeC-201306-v1.json", "w"), indent=1, default=float)
