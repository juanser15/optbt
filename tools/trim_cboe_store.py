"""Smaller copy of the Cboe store: expiries up to MAX_DTE days, and only contracts whose strike was within the band of the forward on some day
of their life (then every row of that contract is kept, so an open trade never loses its prices). Prices are packed without loss: first bid,
hour-to-hour bid changes (d1..) and quote widths (w0..); QuoteHourSource unpacks them.
Usage: python trim_cboe_store.py STORE OUT [MAX_DTE=45]"""
import sys
from pathlib import Path

import pandas as pd

src, out = Path(sys.argv[1]), Path(sys.argv[2])
D = int(sys.argv[3]) if len(sys.argv) > 3 else 45
BAND = {"SPXW": (.80, 1.08), "SPX": (.70, 1.12)}
for root in ("SPXW", "SPX"):
    lo, hi = BAND[root]
    (out / root).mkdir(parents=True, exist_ok=True)
    f = pd.read_parquet(src / f"{root}_fwd.parquet")
    f = f[(f.expiry - f.day).dt.days <= D]
    f.to_parquet(out / f"{root}_fwd.parquet", index=False)
    r = f.set_index(["day", "expiry"])[[f"F{j}" for j in range(7)]]
    r = pd.concat([r.min(axis=1), r.max(axis=1)], axis=1).groupby("expiry").agg({0: "min", 1: "max"})     # lowest and highest forward in the life of the expiry
    n0 = n1 = 0
    for p in sorted((src / root).glob("*.parquet")):
        x = pd.read_parquet(p)
        n0 += len(x)
        x = x[(x.expiry - x.day).dt.days <= D]
        a = x.expiry.map(r[0]), x.expiry.map(r[1])
        x = x[(x.strike >= lo * a[0]) & (x.strike <= hi * a[1])]
        n1 += len(x)
        y = x[["day", "expiry", "type", "strike", "b0"]].copy()
        for j in range(1, 7):
            y[f"d{j}"] = (x[f"b{j}"] - x[f"b{j - 1}"]).astype("int32")
        for j in range(7):
            y[f"w{j}"] = (x[f"a{j}"] - x[f"b{j}"]).astype("int32")
        y.sort_values(["day", "expiry", "type", "strike"]).to_parquet(out / root / p.name, index=False, compression="zstd", compression_level=19,
                                                                      use_dictionary=["day", "expiry", "type", "strike"] + [f"w{j}" for j in range(7)])
    print(root, n0, "->", n1)
