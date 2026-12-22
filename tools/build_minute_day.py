"""One OPRA cbbo-1m day (consolidated best bid/ask at each minute) -> compact per-root minute quotes and forwards.

    python tools/build_minute_day.py RAW.dbn.zst OUTDIR --sha SHA --bytes N [--roots SPY,QQQ,IWM,SPXW] [--max-dte 45]

Stamps: ts_recv is the END of the minute, so minute m (1 = 09:31 ET) holds the book standing at that time.
OUTDIR/<ROOT>/q_YYYYMMDD.parquet: cid, m, bid, ask, bsz, asz (sorted by cid, m; rows exist only when the feed has one).
OUTDIR/<ROOT>/c_YYYYMMDD.parquet: cid, expiry, dte, type, strike.
OUTDIR/<ROOT>/f_YYYYMMDD.parquet: expiry, dte, m, F, n (F = median of K + Cmid - Pmid over the 6 strikes with the
smallest |Cmid - Pmid|; both sides quoted, each spread <= max(0.10, 15% of mid); needs n >= 3).
Kept: standard roots, DTE 0..max_dte, strikes within 4% + 2% sqrt(DTE) of the prior close."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import databento as db
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("raw"); ap.add_argument("out")
ap.add_argument("--sha"); ap.add_argument("--bytes", type=int)
ap.add_argument("--market", required=True, help="folder with <ROOT>.csv closes (SPX.csv for SPXW): prior close = band centre")
ap.add_argument("--roots", default="SPY,QQQ,IWM,SPXW"); ap.add_argument("--max-dte", type=int, default=45)
a = ap.parse_args()
t0 = time.time()
if a.bytes and os.path.getsize(a.raw) != a.bytes:
    raise SystemExit(f"size mismatch {a.raw}")
if a.sha:
    h = hashlib.sha256()
    with open(a.raw, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    if h.hexdigest() != a.sha:
        raise SystemExit(f"sha mismatch {a.raw}")
day = pd.Timestamp(Path(a.raw).name.split("-")[2][:8])
roots = a.roots.split(",")
st = db.DBNStore.from_file(a.raw)
rows = []
for sym, ivs in st.metadata.mappings.items():
    r = sym[:6].strip()
    if len(sym) == 21 and r in roots:
        for iv in ivs:
            if pd.Timestamp(iv["start_date"]) <= day < pd.Timestamp(iv["end_date"]):
                rows.append((int(iv["symbol"]), r, sym[6:12], sym[12], int(sym[13:]) / 1000.0))
C = pd.DataFrame(rows, columns=["iid", "root", "e", "type", "strike"])
if C.iid.duplicated().any():
    raise SystemExit("two symbols on one instrument id")
C["expiry"] = pd.to_datetime("20" + C.e, format="%Y%m%d")
C["dte"] = (C.expiry - day).dt.days
C = C[(C.dte >= 0) & (C.dte <= a.max_dte)].sort_values(["root", "expiry", "type", "strike"]).reset_index(drop=True)
w = 0.03 + 0.02 * np.sqrt(C.dte)  # strike band around the prior close (point in time)
ref = {}
for r in roots:
    px = pd.read_csv(Path(a.market) / f"{'SPX' if r == 'SPXW' else r}.csv", parse_dates=["Date"]).set_index("Date").Close
    ref[r] = float(px[px.index < day].iloc[-1])
C = C[(C.strike / C.root.map(ref) - 1).abs() <= w + 0.01].reset_index(drop=True)
C["cid"] = np.arange(len(C))
lut = np.full(int(C.iid.max()) + 1, -1, np.int32)
lut[C.iid.to_numpy()] = C.cid.to_numpy()
open_ns = pd.Timestamp(f"{day.date()} 09:30", tz="America/New_York").value
P = []
n_in = 0
for x in st.to_ndarray(count=400_000):
    n_in += len(x)
    iid = x["instrument_id"]
    ok = iid < len(lut)
    x, iid = x[ok], iid[ok]
    c = lut[iid]
    k = c >= 0
    x, c = x[k], c[k]
    lv = x.dtype.names
    bp, ap_ = x["bid_px_00"].astype(np.int64), x["ask_px_00"].astype(np.int64)
    bad = 9223372036854775807
    m = (x["ts_recv"].astype(np.int64) - open_ns) / 6e10
    if not len(x):
        continue
    P.append(pd.DataFrame(dict(cid=c, m=np.rint(m).astype(np.int16), bid=np.where(bp == bad, 0, bp / 1e9).astype("f4"),
                               ask=np.where(ap_ == bad, 0, ap_ / 1e9).astype("f4"),
                               bsz=x["bid_sz_00"].astype(np.int32), asz=x["ask_sz_00"].astype(np.int32))))
Q = pd.concat(P, ignore_index=True)
del P
Q = Q[(Q.m >= 1) & (Q.m <= 405)].sort_values(["cid", "m"], kind="stable").drop_duplicates(["cid", "m"], keep="last")
rec = dict(file=Path(a.raw).name, sha256=a.sha, records=n_in, roots={})
Q = Q.merge(C[["cid", "root"]], on="cid")
for r in roots:
    q = Q[Q.root == r].drop(columns="root")
    c = C[C.root == r]
    if q.empty:
        rec["roots"][r] = dict(rows=0)
        continue
    z = q.merge(c[["cid", "expiry", "dte", "type", "strike"]], on="cid")
    z["mid"] = (z.bid + z.ask) / 2
    z = z[(z.bid > 0) & (z.ask >= z.bid) & (z.ask - z.bid <= np.maximum(0.10, 0.15 * z.mid))]
    y = z[z.type == "C"].merge(z[z.type == "P"], on=["expiry", "dte", "strike", "m"], suffixes=("c", "p"))
    y["gap"], y["Fi"] = (y.midc - y.midp).abs(), y.strike + y.midc - y.midp
    y = y.sort_values(["expiry", "m", "gap"], kind="stable").groupby(["expiry", "dte", "m"]).head(6)
    F = y.groupby(["expiry", "dte", "m"]).Fi.agg(F="median", n="size").reset_index()
    F = F[F.n >= 3]
    d = Path(a.out) / r
    d.mkdir(parents=True, exist_ok=True)
    s = day.strftime("%Y%m%d")
    for name, f in (("c", c[["cid", "expiry", "dte", "type", "strike"]]), ("f", F), ("q", q)):  # q last: it marks done
        p = d / f"{name}_{s}.parquet"
        f.to_parquet(str(p) + ".tmp", index=False, compression="zstd")
        os.replace(str(p) + ".tmp", p)
    crossed = float(((q.bid > q.ask) & (q.ask > 0)).mean())
    rec["roots"][r] = dict(rows=len(q), contracts=len(c), minutes=int(q.m.nunique()), expiries=int(c.expiry.nunique()),
                           crossed=round(crossed, 6), ref=ref[r])
rec["secs"] = round(time.time() - t0, 1)
(Path(a.out) / f"receipt_{day.strftime('%Y%m%d')}.json").write_text(json.dumps(rec))
print(json.dumps(rec))
