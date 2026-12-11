"""Ingest Databento OPRA pilot days into a derived research store and log timing/memory per step.

python tools/databento_ingest.py --definition D.parquet --cbbo Q.parquet --out STORE --clock all daily 1m \
    --spot spy_1min.csv --bil BIL_1day.csv --bil-div bil_div.json --div spy_div.json --job-id JOB --bench bench.jsonl
Sources are only read. The store is a local derived cache (not a central base).
"""
from __future__ import annotations

import argparse
import json
import resource
import time
from pathlib import Path

from optbt.data.adapters import databento as db


def _rss_gb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--definition", required=True)
    p.add_argument("--cbbo", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--clock", nargs="+", default=["all", "daily"])
    p.add_argument("--underlying", default="SPY")
    p.add_argument("--spot", required=True)
    p.add_argument("--bil", required=True)
    p.add_argument("--bil-div", required=True)
    p.add_argument("--div", required=True)
    p.add_argument("--job-id", default=None)
    p.add_argument("--bench", default=None)
    a = p.parse_args()
    ext = db.ExternalInputs.from_files(a.spot, a.bil, a.bil_div, a.div)
    for clock in a.clock:
        t0 = time.perf_counter()
        m = db.ingest_day(a.definition, a.cbbo, ext, a.out, underlying=a.underlying, clock=clock,
                          source_meta={"job_id": a.job_id})
        dt = time.perf_counter() - t0
        base = Path(a.out) / f"underlying={a.underlying}" / f"clock={clock}"
        part = base / "_days" / f"date={m['date']}.parquet" if clock == "1m" else base / f"year={m['date'][:4]}" / "part.parquet"
        rec = dict(date=m["date"], clock=clock, rows=m["rows"], seconds=round(dt, 2), peak_rss_gb=round(_rss_gb(), 2),
                   store_bytes=part.stat().st_size, cbbo_bytes=Path(a.cbbo).stat().st_size,
                   iv_coverage=round(m["iv_coverage"], 4), parity_median_abs_bps=m["parity_median_abs_bps"])
        print(json.dumps(rec))
        if a.bench:
            with open(a.bench, "a") as f:
                f.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()
