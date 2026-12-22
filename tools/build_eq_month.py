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

from optbt.data.dbn_lean import UNDEF, DailyBars


def sha256(p: str) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def contracts(store: DailyBars, max_dte: int):
    """(contract frame, contract index, instrument_id, start, end): standard roots whose expiry lies within max_dte of the
    file's month; the interval arrays point into the frame."""
    lo = pd.Timestamp(store.start).strftime("%y%m%d").encode()
    hi = (pd.Timestamp(store.start) + pd.Timedelta(max_dte + 40, "D")).strftime("%y%m%d").encode()
    dig = frozenset(b"0123456789")
    B, six, ids, st, en = store.mappings(lambda s: s[:6].rstrip()[-1] not in dig and lo <= s[6:12] <= hi)
    dg = B[:, 6:12].astype(np.int64) - 48
    exp = ((30 + dg[:, 0] * 10 + dg[:, 1]).astype("datetime64[Y]").astype("datetime64[M]") + (dg[:, 2] * 10 + dg[:, 3] - 1)
           ).astype("datetime64[D]") + (dg[:, 4] * 10 + dg[:, 5] - 1)
    root = pd.Series(np.ascontiguousarray(B[:, :6]).view("S6").ravel()).astype("category")
    k = (B[:, 13:21].astype(np.int64) - 48) @ (10 ** np.arange(7, -1, -1))
    C = pd.DataFrame({"root": root.cat.rename_categories([c.decode().strip() for c in root.cat.categories]),
                      "expiry": exp.astype("datetime64[ns]"),
                      "type": pd.Categorical.from_codes((B[:, 12] == 80).astype(np.int8), ["C", "P"]), "strike": k / 1000.0})
    return C, six, ids, st, en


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
    t0 = time.time()
    if os.path.getsize(a.raw) != a.bytes:
        raise SystemExit(f"{a.raw}: size {os.path.getsize(a.raw)} != catalog {a.bytes}")
    if sha256(a.raw) != a.sha:
        raise SystemExit(f"{a.raw}: sha256 mismatch")
    store = DailyBars(a.raw)
    C, six, ids, st, en = contracts(store, a.max_dte)
    # the file is sorted by session: aggregate each session as soon as the next one starts, so memory stays at ~1 day
    done, buf, n, last, ambiguous = [], [], 0, None, {}

    def flush(x: pd.DataFrame) -> None:
        g = x.groupby(["day", "instrument_id"], sort=False)
        z = g.agg(ref=("close", "median"), lo=("close", "min"), hi=("close", "max"), volume=("volume", "sum"),
                  venues=("publisher_id", "nunique")).reset_index()
        for d, q in z.groupby("day"):           # each session joins only the ids valid that day
            n8 = int(d.strftime("%Y%m%d"))
            v = np.flatnonzero((st <= n8) & (en > n8))
            m = pd.DataFrame({"instrument_id": ids[v], "k": six[v]})
            dup = m.instrument_id.duplicated(keep=False)
            if dup.any():  # overlapping vendor intervals: which contract the bar belongs to is unknown, so drop it
                if dup.mean() > 0.02:
                    raise SystemExit(f"{d.date()}: {dup.mean():.1%} of instrument ids map to two contracts")
                ambiguous[str(d.date())] = int(m.instrument_id[dup].nunique())
                m = m[~dup]
            q = q.merge(m, on="instrument_id", how="inner")
            q = pd.concat([q[["day", "ref", "lo", "hi", "volume", "venues"]], C.take(q.k.to_numpy()).reset_index(drop=True)], axis=1)
            dte = (q["expiry"] - q["day"]).dt.days
            done.append(q[(dte >= 1) & (dte <= a.max_dte)])

    for r in store.records():
        n += len(r)
        if (r["close"] == UNDEF).any() or (r["close"] < 0).any():
            raise SystemExit("ohlcv-1d close has undefined or negative values")
        x = pd.DataFrame({"day": (r["ts_event"] // 86_400_000_000_000).astype("datetime64[D]").astype("datetime64[ns]"),
                          "instrument_id": r["instrument_id"], "publisher_id": r["publisher_id"],
                          "close": r["close"] / 1e9, "volume": r["volume"].astype(np.int64)})
        if not x["day"].is_monotonic_increasing or (last is not None and x["day"].iloc[0] < last):
            raise SystemExit("file is not sorted by session")
        last = x["day"].iloc[-1]
        old = x["day"] < last
        if old.any() or (buf and buf[-1]["day"].iloc[-1] < last):
            flush(pd.concat([*buf, x[old]], ignore_index=True))
            buf = []
        buf.append(x[~old])
    flush(pd.concat(buf, ignore_index=True))
    c = pd.concat(done, ignore_index=True)[["day", "root", "expiry", "type", "strike", "ref", "lo", "hi", "volume", "venues"]]
    del done, buf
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
               roots=len(keep), roots_total=int(len(vol)), days=int(c.day.nunique()), ambiguous_ids_dropped=ambiguous, secs=round(time.time() - t0, 1),
               top_volume_share=round(float(vol.iloc[: a.top].sum() / vol.sum()), 4))
    (out / f"receipt_{month}.json").write_text(json.dumps(rec))
    if not a.keep_raw:
        os.remove(a.raw)
    print(json.dumps(rec), flush=True)


if __name__ == "__main__":
    main()
