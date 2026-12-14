"""Build a daily CBOE chain store (plus market inputs) from the CBOE lake on the rclone remote.

Read-only on the lake: partitions are copied to a local cache, never written back. Output is a store the web app
discovers on its own (data/stores/<name>/underlying=U/clock=daily + market/).

    python tools/build_cboe_store.py --name cboe_spy --years 2012-2023
Secrets: RCLONE_CONFIG_B64 (lake), FRED_API_KEY (DTB3), TWELVE_DATA_API_KEY (daily close, dividends).
"""
from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path

import pandas as pd

from optbt.data.adapters.cboe import ingest_cboe
from optbt.data.fetch import apis
from optbt.data.fetch.lake import RcloneRemote

LAKES = ("cboe-lake-v2/lake", "cboe-lake-v2-compact-2021-2022-v1/lake")


def lake_parts(remote: RcloneRemote, underlying: str, years: set[int]) -> dict[int, list[str]]:
    """year -> remote-relative part files; the first lake that has a year wins (no overlap across lakes)."""
    out: dict[int, list[str]] = {}
    for base in LAKES:
        try:
            ls = remote._run("lsf", "-R", "--files-only", f"{remote.remote}/{base}/ugroup={underlying}").decode()
        except RuntimeError:
            continue
        found: dict[int, list[str]] = {}
        for rel in ls.splitlines():
            m = re.match(r"year=(\d{4})/.+\.parquet$", rel)
            if m and int(m.group(1)) in years and int(m.group(1)) not in out:
                found.setdefault(int(m.group(1)), []).append(f"{base}/ugroup={underlying}/{rel}")
        out.update(found)
    return out


def market(store: Path, underlying: str, start: pd.Timestamp, end: pd.Timestamp, ext: Path, td_key: str,
           fred_key: str, http_get=None) -> None:
    ext.mkdir(parents=True, exist_ok=True)
    rate, bars, divs = ext / "DTB3.csv", ext / f"{underlying}_1day.csv", ext / f"{underlying}_div.json"
    apis.fred_series("DTB3", start - pd.Timedelta(days=30), end, fred_key, str(rate), http_get=http_get)
    apis.twelve_data_bars(underlying, start - pd.Timedelta(days=400), end, "1day", td_key, str(bars), http_get=http_get)
    apis.twelve_data_dividends(underlying, start - pd.Timedelta(days=760), end, td_key, str(divs), http_get=http_get)
    mk = store / "market"
    mk.mkdir(parents=True, exist_ok=True)
    r = pd.read_csv(rate, parse_dates=["date"]).dropna()
    pd.DataFrame({"irx": r["value"].values}, index=pd.DatetimeIndex(r["date"])).to_parquet(mk / "irx.parquet")
    b = pd.read_csv(bars, parse_dates=["datetime"])
    pd.DataFrame({"close": b["close"].values}, index=pd.DatetimeIndex(b["datetime"].dt.normalize())
                 ).to_parquet(mk / "spy_close.parquet")
    d = json.loads(divs.read_text())["dividends"]
    pd.DataFrame({"div": [float(x["amount"]) for x in d]}, index=pd.to_datetime([x["ex_date"] for x in d])
                 ).to_parquet(mk / "spy_div.parquet")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="cboe_spy")
    ap.add_argument("--underlying", default="SPY")
    ap.add_argument("--years", default="2012-2023", help="e.g. 2019-2021")
    ap.add_argument("--remote", default=os.environ.get("CBOE_REMOTE", "cboe:CBOE Data"))
    ap.add_argument("--data", default="data")
    a = ap.parse_args(argv)
    y0, _, y1 = a.years.partition("-")
    years = set(range(int(y0), int(y1 or y0) + 1))
    data = Path(a.data)
    cache, store = data / "raw" / "cboe-lake" / a.underlying, data / "stores" / a.name

    remote = RcloneRemote(a.remote)
    parts = lake_parts(remote, a.underlying, years)
    missing = sorted(years - set(parts))
    if missing:
        print(f"not in the lake, skipped: {missing}")
    local = []
    for y in sorted(parts):
        for rel in parts[y]:
            dest = cache / rel.split(f"ugroup={a.underlying}/", 1)[1]
            if not dest.exists():
                print(f"copy {rel}", flush=True)
                dest.parent.mkdir(parents=True, exist_ok=True)
                remote.read(rel, str(dest))
            local.append(str(dest))
    for m in ingest_cboe(local, str(store), underlying=a.underlying, clock="daily"):
        print(f"{m['year']}: {m['rows']} rows {m['first_ts']}..{m['last_ts']} crossed={m['dropped_crossed']}", flush=True)
    s, e = pd.Timestamp(f"{min(parts)}-01-01"), pd.Timestamp(f"{max(parts)}-12-31")
    market(store, a.underlying, s, e, data / "external" / a.name, os.environ["TWELVE_DATA_API_KEY"],
           os.environ["FRED_API_KEY"])
    print(f"store ready: {store}")


if __name__ == "__main__":
    main()
