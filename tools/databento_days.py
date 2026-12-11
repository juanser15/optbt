"""Five-day validation driver: download (temporary Drive URL) -> SHA-256 vs Meridium journal -> extract SPY subset ->
delete raw -> ingest clocks. Raw journals on Drive are never modified. Prints one JSON line of timings per day."""
import json, os, subprocess, sys, time, resource
from pathlib import Path
from optbt.data.adapters import databento as db

RAW = Path("/home/claude/meridium_dbn/raw5"); SUB = Path("/home/claude/meridium_dbn/subset"); E = Path("/home/claude/meridium_dbn/external")
STORE = "/home/claude/meridium_dbn/store_databento"
urls = json.load(open(RAW / "urls.json"))
jr = {}
for jf in ("state_03A.json", "state_03FULL.json"):
    for j in json.load(open(RAW / jf))["jobs"].values():
        for f in j["files"].values():
            jr[f["filename"]] = (f["sha256"], f["size"], j["job_id"])
ext = db.ExternalInputs.from_files(str(E / "spy_1min_2025-12_2026-12-v1.csv"), str(E / "BIL_1day-v1.csv"),
                                   str(E / "bil_div_hist-v1.json"), str(E / "spy_div_hist-v1.json"),
                                   spot_max_age="15min")
for day in sys.argv[1:]:
    rec, t0 = {"date": day}, time.perf_counter()
    files = {}
    for kind, key in (("cbbo-1m", f"cbbo_{day[4:]}"), ("definition", f"def_{day[4:]}")):
        name = f"opra-pillar-{day}.{kind}.dbn.zst"
        p = RAW / name
        t = time.perf_counter()
        subprocess.run(["curl", "-s", "-o", str(p), urls[key]], check=True)
        sha = db.file_sha256(str(p))
        exp_sha, exp_size, job = jr[name]
        if sha != exp_sha or p.stat().st_size != exp_size:
            raise SystemExit(f"{name}: sha/size mismatch vs journal")
        rec[f"dl_{kind}_s"] = round(time.perf_counter() - t, 1); rec[f"{kind}_bytes"] = exp_size; rec[f"{kind}_job"] = job
        files[kind] = p
    t = time.perf_counter()
    d_p, q_p = db.extract_dbn(str(files["definition"]), str(files["cbbo-1m"]), "SPY", str(SUB))
    rec["extract_s"] = round(time.perf_counter() - t, 1); rec["subset_bytes"] = os.path.getsize(q_p) + os.path.getsize(d_p)
    for p in files.values():
        p.unlink()
    for clock in ("daily", "all", "1m"):
        t = time.perf_counter()
        m = db.ingest_day(d_p, q_p, ext, STORE, clock=clock,
                          source_meta={"job_cbbo": rec["cbbo-1m_job"], "job_definition": rec["definition_job"],
                                       "raw_sha256": {k: jr[f"opra-pillar-{day}.{k}.dbn.zst"][0] for k in ("cbbo-1m", "definition")}})
        rec[f"ingest_{clock}_s"] = round(time.perf_counter() - t, 1)
    rec.update(rows_all=None, iv_coverage=round(m["iv_coverage"], 4), parity_bps=round(m["parity_median_abs_bps"], 2),
               total_s=round(time.perf_counter() - t0, 1), peak_rss_gb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2))
    print(json.dumps(rec), flush=True)
    with open("/home/claude/meridium_dbn/bench-5day-v1.jsonl", "a") as f:
        f.write(json.dumps(rec) + "\n")
