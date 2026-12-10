"""Build the local chain store from the CBOE sources (read-only; nothing in the sources is modified)."""
import glob
import sys
import time

from optbt.data.adapters.cboe import ingest_cboe
from optbt.data.manifest import data_version

SP = "/home/claude/spyth"
OUT = sys.argv[1] if len(sys.argv) > 1 else "store"
WHICH = sys.argv[2] if len(sys.argv) > 2 else "daily,all"

if "market" in WHICH or "daily" in WHICH:
    import shutil
    from pathlib import Path
    Path(OUT, "market").mkdir(parents=True, exist_ok=True)
    for f in ("irx.parquet", "spy_div.parquet", "spy_close.parquet"):
        shutil.copy(f"{SP}/{f}", Path(OUT, "market", f))
if "daily" in WHICH:
    t = time.time()
    m = ingest_cboe(sorted(glob.glob(f"{SP}/wide/*.parquet")), OUT, clock="daily")
    print("daily", data_version(m), sum(x["rows"] for x in m), "rows", sum(x["dropped_crossed"] for x in m), "crossed",
          round(time.time() - t, 1), "s", flush=True)
if "all" in WHICH:
    t = time.time()
    # root-bearing full chains first; extracted 4-leg files only fill keys the full chains lack (2021-22)
    src = sorted(glob.glob(f"{SP}/raw_years/*.parquet")) + sorted(glob.glob(f"{SP}/daily/d_*.parquet")) + [f"{SP}/p2_compact_all.parquet"]
    m = ingest_cboe(src, OUT, clock="all")
    print("all", data_version(m), sum(x["rows"] for x in m), "rows", sum(x["dropped_crossed"] for x in m), "crossed",
          round(time.time() - t, 1), "s", flush=True)
if "legacy4" in WHICH:
    # exact input of the 2026-12-10 v1 study (4-leg extracts, first row in file order) -- golden replication only
    src = [f"{SP}/p2_compact_all.parquet"] + sorted(glob.glob(f"{SP}/daily/d_*.parquet"))
    m = ingest_cboe(src, OUT + "_legacy4", clock="all", dedupe="legacy_first_row")
    print("legacy4", data_version(m), sum(x["rows"] for x in m), "rows", flush=True)
