"""Smaller copy of the 1-minute quote store, prices unchanged. Per session: expiries up to MAX_DTE days and only contracts whose strike came within a band
of the forward on some day of their life (then the contract is kept every day). Reserved sessions are left out.
q_ files become cid, dm, db (minute and bid changes, bid in cents) and w (quote width in cents); quote sizes are dropped. `read_quotes` unpacks them.
Usage: python pack_minutes.py STORE MARKET OUT [ROOTS=SPXW,SPY,QQQ,IWM] [MAX_DTE=7]"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from optbt.intraday.data import MinuteStore

st, out = MinuteStore(sys.argv[1], sys.argv[2]), Path(sys.argv[3])
roots, D = (sys.argv[4] if len(sys.argv) > 4 else "SPXW,SPY,QQQ,IWM").split(","), int(sys.argv[5]) if len(sys.argv) > 5 else 7
out.mkdir(parents=True, exist_ok=True)
if (st.base / "RESERVED.json").exists():
    shutil.copy(st.base / "RESERVED.json", out / "RESERVED.json")
for r in roots:
    (out / r).mkdir(exist_ok=True)
    wide = 1.0 if r in ("SPXW", "SPY") else 1.4
    C, days = {}, st.days(r)
    for d in days:
        c = pd.read_parquet(st.base / r / f"c_{d:%Y%m%d}.parquet")
        f = pd.read_parquet(st.base / r / f"f_{d:%Y%m%d}.parquet").groupby("dte").F.agg(["min", "max"])
        c = c[(c.dte <= D) & c.dte.isin(f.index)]
        b = wide * (0.02 + 0.013 * np.sqrt(c.dte + 1))
        c["near"] = (c.strike >= c.dte.map(f["min"]) * (1 - b)) & (c.strike <= c.dte.map(f["max"]) * (1 + b))
        C[d] = c
    a = pd.concat(C.values())
    keep = set(map(tuple, a.loc[a.near, ["expiry", "type", "strike"]].itertuples(index=False)))
    n = 0
    for d in days:
        s = f"{d:%Y%m%d}"
        c = C[d]
        c = c[[t in keep for t in c[["expiry", "type", "strike"]].itertuples(index=False, name=None)]].drop(columns="near")
        q = pd.read_parquet(st.base / r / f"q_{s}.parquet", columns=["cid", "m", "bid", "ask"])
        q = q[q.cid.isin(c.cid)].sort_values(["cid", "m"])
        b, k = (q.bid.astype(float) * 100).round().astype("int32"), (q.ask.astype(float) * 100).round().astype("int32")
        new = q.cid.ne(q.cid.shift())
        y = pd.DataFrame(dict(cid=q.cid, dm=np.where(new, q.m, q.m.diff().fillna(0)).astype("int16"), db=np.where(new, b, b.diff().fillna(0)).astype("int32"), w=(k - b).astype("int32")))
        y.to_parquet(out / r / f"q_{s}.parquet", index=False, compression="zstd", compression_level=19, row_group_size=100000)
        c.to_parquet(out / r / f"c_{s}.parquet", index=False, compression="zstd")
        f = pd.read_parquet(st.base / r / f"f_{s}.parquet")
        f[f.dte <= D].to_parquet(out / r / f"f_{s}.parquet", index=False, compression="zstd")
        n += len(y)
    print(r, len(days), "days", n, "quotes", round(sum(p.stat().st_size for p in (out / r).iterdir()) / 1e6), "MB", flush=True)
