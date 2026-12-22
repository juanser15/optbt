"""Remove the 5 worst SPX 0DTE condor trades and recompute. Input: parquet written by spx_condor_wings-v2.py.
CAGR = (1+total)^(252/n)-1; Sharpe = mean/std of daily returns x sqrt(252), no cash rate. Removed days are dropped from n.
Usage: python spx_condor_worst5-v1.py WINGS.parquet"""
import sys

import numpy as np
import pandas as pd

pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
D = pd.read_parquet(sys.argv[1]); D = D[D.delta == 0.15].sort_values("day")


def stats(r):
    e = np.r_[1.0, (1 + r).cumprod()]
    return dict(n=len(r), total=100 * (e[-1] - 1), cagr=100 * (e[-1] ** (252 / len(r)) - 1), vol=100 * r.std() * 252 ** .5,
                sharpe=r.mean() / r.std() * 252 ** .5, maxdd=100 * (e / np.maximum.accumulate(e) - 1).min(), skew=r.skew(), win=100 * (r > 0).mean())


for f in ("cross", "mid"):
    o = []
    for w, g in D.groupby("width"):
        c = f"ret|{f}|expiry"
        K = g.strikes.str.split("/", expand=True).astype(float)
        S = g.F + g.move                                                      # 15:50 forward, only to rank tied full losses
        beyond = np.maximum(K[1] - S, S - K[2])
        g = g.assign(beyond=beyond, r=g[c]).sort_values(["r", "beyond"], ascending=[True, False])
        g["r2"] = g.r.round(6); g = g.sort_values(["r2", "beyond"], ascending=[True, False])
        if f == "cross":
            print(f"\nwidth {w}: full losses {(g.r < -0.0099).sum()}, losing days {(g.r <= 0).sum()}")
            print(g.head(5)[["day", "strikes", "F", "move", "credit", f"pts|{f}|expiry", "r"]].round(4).to_string(index=False))
        r = g.sort_values("day").r
        o.append(dict(width=w, set="all", **stats(r)))
        o.append(dict(width=w, set="ex worst 5", **stats(g.iloc[5:].sort_values("day").r)))
        o.append(dict(width=w, set="ex worst5+best5", **stats(g.iloc[5:-5].sort_values("day").r)))
        k = next((k for k in range(60) if (1 + g.iloc[k:].r).prod() >= 1), None); o[-3]["drop_to_breakeven"] = k
    print(f"\n== fills {f}"); print(pd.DataFrame(o).round(2).to_string(index=False))
