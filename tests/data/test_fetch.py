"""On-demand data loading: Meridium lake via a remote (rclone in production, a local folder in tests), Twelve Data
and FRED over HTTP (faked here), and the loader that turns a date range into a store the engine can read."""
import hashlib
import json
import shutil
from pathlib import Path

import pandas as pd
import pytest

from optbt.data.fetch import apis, lake, loader

FX = Path(__file__).resolve().parents[1] / "fixtures"


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


@pytest.fixture
def fake_lake(tmp_path):
    """A lake folder laid out like Meridium's (raw/<schema>/<date>/<job>/<file>) with a journal."""
    root = tmp_path / "lake"
    files = {"opra-pillar-20251208.cbbo-1m.parquet": FX / "databento_spy_20251208_0dte_cbbo1m.parquet",
             "opra-pillar-20251208.definition.parquet": FX / "databento_spy_20251208_0dte_definition.parquet"}
    jobs = {}
    for name, src in files.items():
        schema = name.split(".")[1]
        rel = f"raw/{schema}/2025-12-08/abc/JOB-{schema}/{name}"
        (root / rel).parent.mkdir(parents=True)
        shutil.copy(src, root / rel)
        jobs[f"JOB-{schema}"] = {"job_id": f"JOB-{schema}", "phase": "raw_verified",
                                 "request": {"schema": schema, "start": "2025-12-08T00:00:00+00:00"},
                                 "files": {name: {"filename": name, "size": src.stat().st_size, "sha256": _sha(src),
                                                  "raw_path": rel}}}
    (root / "state").mkdir()
    (root / "state" / "journal.json").write_text(json.dumps({"jobs": jobs}))
    return root


def test_lake_index_and_fetch_verifies_sha(fake_lake, tmp_path):
    L = lake.MeridiumLake(lake.LocalRemote(str(fake_lake)), journals=["state/journal.json"])
    assert L.days("cbbo-1m") == [pd.Timestamp("2025-12-08")]
    p = L.fetch(pd.Timestamp("2025-12-08"), "cbbo-1m", str(tmp_path / "dl"))
    assert Path(p).exists() and _sha(p) == L.index["opra-pillar-20251208.cbbo-1m.parquet"]["sha256"]


def test_lake_fetch_rejects_corrupt_file(fake_lake, tmp_path):
    f = next(fake_lake.glob("raw/cbbo-1m/**/*.parquet"))
    f.write_bytes(f.read_bytes()[:-10])
    L = lake.MeridiumLake(lake.LocalRemote(str(fake_lake)), journals=["state/journal.json"])
    with pytest.raises(lake.IntegrityError):
        L.fetch(pd.Timestamp("2025-12-08"), "cbbo-1m", str(tmp_path / "dl"))
    assert not list((tmp_path / "dl").glob("*"))  # a bad download is not left behind


def test_lake_missing_day_says_which(fake_lake, tmp_path):
    L = lake.MeridiumLake(lake.LocalRemote(str(fake_lake)), journals=["state/journal.json"])
    with pytest.raises(KeyError, match="2025-12-09"):
        L.fetch(pd.Timestamp("2025-12-09"), "cbbo-1m", str(tmp_path))


def test_rclone_remote_never_prints_config(monkeypatch, tmp_path):
    import base64
    monkeypatch.setenv("RCLONE_CONFIG_B64", base64.b64encode(b"[m]\ntype = drive\ntoken = SECRET\n").decode())
    r = lake.RcloneRemote("m:lake")
    cfg = Path(r.config_path)
    assert cfg.read_text().endswith("SECRET\n") and oct(cfg.stat().st_mode)[-3:] == "600"
    assert "SECRET" not in repr(r)


# ---- APIs (HTTP faked) ------------------------------------------------------------------------------------------
def test_twelve_data_bars_paginates_and_writes_csv(tmp_path):
    calls = []

    def fake_get(url, params):
        calls.append(params)
        start = pd.Timestamp(params["start_date"])
        vals = [{"datetime": str(start + pd.Timedelta(minutes=i)), "open": "1", "high": "1", "low": "1",
                 "close": str(600 + i), "volume": "10"} for i in range(3)]
        return {"status": "ok", "values": list(reversed(vals))}  # Twelve Data returns newest first

    out = tmp_path / "bars.csv"
    apis.twelve_data_bars("SPY", "2025-12-01", "2025-12-31", "1min", "KEY", str(out), http_get=fake_get, days_per_call=10)
    df = pd.read_csv(out, parse_dates=["datetime"])
    assert len(calls) == 4 and all(c["apikey"] == "KEY" and c["timezone"] == "America/New_York" for c in calls)
    assert df.datetime.is_monotonic_increasing and df.datetime.is_unique and list(df.columns[:2]) == ["datetime", "open"]


def test_twelve_data_error_is_raised(tmp_path):
    with pytest.raises(apis.ApiError, match="apikey"):
        apis.twelve_data_bars("SPY", "2025-12-01", "2025-12-02", "1day", "BAD", str(tmp_path / "x.csv"),
                              http_get=lambda u, p: {"status": "error", "message": "invalid apikey"})


def test_fred_series_writes_date_value(tmp_path):
    def fake_get(url, params):
        assert params["series_id"] == "DTB3" and params["api_key"] == "K"
        return {"observations": [{"date": "2025-12-05", "value": "3.62"}, {"date": "2025-12-08", "value": "."}]}
    out = tmp_path / "dtb3.csv"
    apis.fred_series("DTB3", "2025-12-01", "2025-12-31", "K", str(out), http_get=fake_get)
    df = pd.read_csv(out)
    assert list(df.columns) == ["date", "value"] and df.value.isna().sum() == 1


# ---- loader -----------------------------------------------------------------------------------------------------
def test_loader_builds_a_store_the_engine_reads(fake_lake, tmp_path):
    from optbt.data.market import MarketData
    from optbt.data.store import ChainStore
    ext = tmp_path / "ext"
    ext.mkdir()
    shutil.copy(FX / "ext_spy_1min_20251208.csv", ext / "SPY_1min.csv")
    bars = pd.read_csv(FX / "ext_spy_1min_20251208.csv", parse_dates=["datetime"])
    day = bars.groupby(bars.datetime.dt.normalize()).close.last()
    pd.DataFrame({"datetime": ["2025-12-05", "2025-12-08"], "close": [683.0, day.iloc[-1]]}).to_csv(ext / "SPY_1day.csv", index=False)
    shutil.copy(FX / "ext_spy_div_hist.json", ext / "SPY_div.json")
    pd.DataFrame({"date": ["2025-12-05"], "value": [3.62]}).to_csv(ext / "DTB3.csv", index=False)
    L = lake.MeridiumLake(lake.LocalRemote(str(fake_lake)), journals=["state/journal.json"])
    log = []
    res = loader.load_meridium(L, "SPY", "2025-12-01", "2025-12-31", str(tmp_path / "store"), clocks=("all", "1m"),
                               external_dir=str(ext), work_dir=str(tmp_path / "work"), progress=log.append)
    assert res["days"] == ["2025-12-08"] and res["rows"]["all"] > 0
    st = ChainStore(str(tmp_path / "store"), clock="1m")
    mk = MarketData(str(tmp_path / "store"), clock="1m")
    assert len(st.calendar) == 390 and mk.rate("2025-12-08") == pytest.approx(0.0362)
    assert any("2025-12-08" in m for m in log)
    assert not list((tmp_path / "work").glob("raw/*"))  # raw downloads deleted after extraction
