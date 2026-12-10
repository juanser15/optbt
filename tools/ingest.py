"""Build the local chain store from the CBOE sources (read-only; nothing in the sources is modified)."""
import glob
import sys
import time

from optbt.data.adapters.cboe import ingest_cboe
from optbt.data.manifest import data_version

SP = "/home/claude/spyth"
OUT = sys.argv[1] if len(sys.argv) > 1 else "store"
WHICH = sys.argv[2] if len(sys.argv) > 2 else "daily,all"

if "daily" in WHICH:
    t = time.time()
    m = ingest_cboe(sorted(glob.glob(f"{SP}/wide/*.parquet")), OUT, clock="daily")
    print("daily", data_version(m), sum(x["rows"] for x in m), "rows", sum(x["dropped_crossed"] for x in m), "crossed",
          round(time.time() - t, 1), "s", flush=True)
if "all" in WHICH:
    t = time.time()
    src = [f"{SP}/p2_compact_all.parquet"] + sorted(glob.glob(f"{SP}/daily/d_*.parquet")) + sorted(glob.glob(f"{SP}/raw_years/*.parquet"))
    m = ingest_cboe(src, OUT, clock="all")
    print("all", data_version(m), sum(x["rows"] for x in m), "rows", sum(x["dropped_crossed"] for x in m), "crossed",
          round(time.time() - t, 1), "s", flush=True)
