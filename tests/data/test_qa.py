import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

from optbt.data.qa import chain_qa

ROOT = Path(__file__).resolve().parents[2]


def test_chain_qa_report(daily_store, legacy_market):
    days = daily_store.calendar[::150]
    q = chain_qa(daily_store, legacy_market, days)
    assert q["n_snapshots"] == len(days)
    for k in ("parity_resid_median", "parity_resid_p95", "call_monotone_violation_rate",
              "put_monotone_violation_rate", "negative_time_value_rate", "dropped_crossed", "dropped_ambiguous_root",
              "parity_spot_ts", "spot_spread_crossed_ts"):
        assert k in q, k
    assert q["parity_resid_median"] < 0.10
    assert q["call_monotone_violation_rate"] < 0.02 and q["put_monotone_violation_rate"] < 0.02
    assert q["negative_time_value_rate"] < 0.02


def test_qa_cli_writes_versioned_report(tmp_path, store_root):
    out = tmp_path / "chain-qa-v1.json"
    cmd = [sys.executable, "-m", "optbt.cli", "qa", "--store", str(store_root), "--every", "500", "--out", str(out)]
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stderr
    assert json.loads(out.read_text())["n_snapshots"] > 3
    assert subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT).returncode != 0  # never overwritten
