"""One monthly OPRA ohlcv-1d file (ALL_SYMBOLS) -> consolidated daily option bars for the most active roots.

    python tools/build_eq_month.py RAW.dbn.zst OUTDIR --sha <sha256> --bytes <n> [--top 1000] [--max-dte 70]

Symbols come from the file's own symbology mappings (raw_symbol = OSI, valid over [start_date, end_date)). Venue bars
are aggregated per (day, instrument_id): ref = median venue close, lo/hi = min/max venue close, volume summed,
venues = number of publishers. Kept: standard roots (no trailing digit, i.e. no adjusted deliverables),
DTE 1..max_dte calendar days, and the `top` roots by the month's option volume (research-time universe filter; the
strategy re-selects its universe point-in-time). Writes OUTDIR/bars_YYYY-MM.parquet and receipt_YYYY-MM.json;
deletes the raw file only after a successful write (unless --keep-raw)."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd


def sha256(p: str) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def mapping(store) -> pd.DataFrame:
    rows = []
    for sym, ivs in store.metadata.mappings.items():
        if len(sym) != 21 or sym[:6].strip()[-1:].isdigit():
            continue
        for iv in ivs:
            rows.append((int(iv["symbol"]), np.datetime64(iv["start_date"]), np.datetime64(iv["end_date"]), sym))
    return pd.DataFrame(rows, columns=["instrument_id", "start", "end", "symbol"])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("raw")
    ap.add_argument("out")
    ap.add_argument("--sha", required=True)
    ap.add_argument("--bytes", type=int, required=True)
    ap.add_argument("--top", type=int, default=1000)
    ap.add_argument("--max-dte", type=int, default=70)
    ap.add_argument("--keep-raw", action="store_true")
    a = ap.parse_args(argv)
    import databento as db
    t0 = time.time()
    if os.path.getsize(a.raw) != a.bytes:
        raise SystemExit(f"{a.raw}: size {os.path.getsize(a.raw)} != catalog {a.bytes}")
    if sha256(a.raw) != a.sha:
        raise SystemExit(f"{a.raw}: sha256 mismatch")
    store = db.DBNStore.from_file(a.raw)
    mp = mapping(store)
    # the file is sorted by session: aggregate each session as soon as the next one starts, so memory stays at ~1 day
    done, buf, n, last = [], [], 0, None

    def flush(x: pd.DataFrame) -> None:
        g = x.groupby(["day", "instrument_id"], sort=False)
        done.append(g.agg(ref=("close", "median"), lo=("close", "min"), hi=("close", "max"), volume=("volume", "sum"),
                          venues=("publisher_id", "nunique")).reset_index())

    for df in store.to_df(count=1_000_000, map_symbols=False):
        n += len(df)
        day = df.index.tz_convert("UTC").tz_localize(None).normalize()
        x = pd.DataFrame({"day": day.values, "instrument_id": df["instrument_id"].to_numpy(np.uint32),
                          "publisher_id": df["publisher_id"].to_numpy(np.uint16),
                          "close": df["close"].to_numpy(np.float64), "volume": df["volume"].to_numpy(np.int64)})
        if x["close"].isna().any() or (x["close"] < 0).any():
            raise SystemExit("ohlcv-1d close has NaN or negative values")
        if not x["day"].is_monotonic_increasing or (last is not None and x["day"].iloc[0] < last):
            raise SystemExit("file is not sorted by session")
        last = x["day"].iloc[-1]
        old = x["day"] < last
        if old.any() or (buf and buf[-1]["day"].iloc[-1] < last):
            flush(pd.concat([*buf, x[old]], ignore_index=True))
            buf = []
        buf.append(x[~old])
    flush(pd.concat(buf, ignore_index=True))
    agg = pd.concat(done, ignore_index=True)
    del done, buf
    mp = mp[mp["instrument_id"].isin(agg["instrument_id"].unique())]
    s = mp["symbol"]                      # parse each symbol once, with compact dtypes, before joining the bars
    mp = pd.DataFrame({"instrument_id": mp["instrument_id"].astype(np.uint32), "start": mp["start"], "end": mp["end"],
                       "expiry": pd.to_datetime("20" + s.str[6:12], format="%Y%m%d"),
                       "type": s.str[12].astype("category"), "strike": s.str[13:].astype(int) / 1000.0,
                       "root": s.str[:6].str.strip().astype("category")})
    agg = agg.merge(mp, on="instrument_id", how="inner")
    agg = agg[(agg["day"] >= agg["start"]) & (agg["day"] < agg["end"])]
    dte = (agg["expiry"] - agg["day"]).dt.days
    c = agg.loc[(dte >= 1) & (dte <= a.max_dte), ["day", "root", "expiry", "type", "strike", "ref", "lo", "hi", "volume",
                                                    "venues"]]
    if c.duplicated(["day", "root", "expiry", "type", "strike"]).any():
        raise SystemExit("two instrument ids map to one contract-day")
    vol = c.groupby("root", observed=True).volume.sum().sort_values(ascending=False)
    keep = vol.index[: a.top]
    c = c[c.root.isin(keep)]
    c["root"], c["type"] = c["root"].astype(str), c["type"].astype(str)
    c = c.sort_values(["day", "root", "expiry", "type", "strike"]).reset_index(drop=True)
    for col in ("ref", "lo", "hi"):
        c[col] = c[col].astype("float32")
    c["venues"] = c["venues"].astype("int16")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    month = c.day.min().strftime("%Y-%m")
    tmp = out / f".bars_{month}.parquet"
    c.to_parquet(tmp, index=False)
    tmp.rename(out / f"bars_{month}.parquet")
    rec = dict(file=os.path.basename(a.raw), sha256=a.sha, bytes=a.bytes, decoded_rows=n, kept_rows=len(c),
               roots=len(keep), roots_total=int(len(vol)), days=int(c.day.nunique()), secs=round(time.time() - t0, 1),
               top_volume_share=round(float(vol.iloc[: a.top].sum() / vol.sum()), 4))
    (out / f"receipt_{month}.json").write_text(json.dumps(rec))
    if not a.keep_raw:
        os.remove(a.raw)
    print(json.dumps(rec), flush=True)


if __name__ == "__main__":
    main()
