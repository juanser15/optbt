"""Hourly OPRA trade bars (Core 40, ohlcv-1h) -> one small parquet per month with the roots that are needed.
Input: urls.json {month: link}, sums.json {month: [bytes, sha256]} from the inventory. Originals are only read; each month is checked
against its sha256 before use. Output columns: day, m (minutes after 09:30 New York at the END of the bar), root, expiry, type, strike,
open, high, low, close, volume. Several venues in one hour: volume-weighted close/open, max high, min low.
Usage: python build_hour_bars.py WORKDIR OUTDIR [ROOT ...]"""
import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.dataset as ds
import requests

work, out, roots = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:] or ["SPX", "SPXW"]
MAX_DTE = 70


def one(a):
    mo, url, size, sha = a
    f = out / f"h_{mo}.parquet"
    if f.exists():
        return mo, "have"
    tmp = work / f"tmp_{mo}.parquet"
    h = hashlib.sha256()
    with requests.get(url, stream=True, timeout=120) as r, open(tmp, "wb") as w:
        r.raise_for_status()
        for c in r.iter_content(1 << 20):
            h.update(c); w.write(c)
    if h.hexdigest() != sha:
        return mo, f"SHA MISMATCH {tmp.stat().st_size} vs {size}"
    t = ds.dataset(tmp).to_table(columns=["timestamp", "root", "expiration", "right", "strike_milli", "open_nano", "high_nano", "low_nano",
                                          "close_nano", "volume"], filter=pc.field("root").isin(roots)).to_pandas()
    tmp.write_bytes(b""); tmp.unlink()
    ny = t.timestamp.dt.tz_convert("America/New_York")
    d = pd.DataFrame(dict(day=ny.dt.normalize().dt.tz_localize(None), m=((ny.dt.hour + 1) * 60 - 570).astype("int16"), root=t.root,
                          expiry=pd.to_datetime(t.expiration), type=t.right, strike=t.strike_milli / 1000.0, volume=t.volume.astype("int64"),
                          **{c: t[f"{c}_nano"] / 1e9 for c in ("open", "high", "low", "close")}))
    d = d[(d.expiry - d.day).dt.days.between(0, MAX_DTE) & (d.volume > 0)]
    k = ["day", "m", "root", "expiry", "type", "strike"]
    d["cv"], d["ov"] = d.close * d.volume, d.open * d.volume
    g = d.groupby(k, as_index=False, observed=True).agg(cv=("cv", "sum"), ov=("ov", "sum"), high=("high", "max"), low=("low", "min"), volume=("volume", "sum"))
    g["close"], g["open"] = g.cv / g.volume, g.ov / g.volume
    g.drop(columns=["cv", "ov"]).to_parquet(f, index=False)
    return mo, f"{len(g)} rows"


if __name__ == "__main__":
    out.mkdir(parents=True, exist_ok=True)
    u, s = json.loads((work / "urls.json").read_text()), json.loads((work / "sums.json").read_text())
    jobs = [(k, u[k], *s[k]) for k in sorted(u)]
    with ProcessPoolExecutor(2) as ex:
        for r in ex.map(one, jobs):
            print(*r, flush=True)
