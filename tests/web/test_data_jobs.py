"""'Cargar datos' from the web front: a background job that fills external inputs and builds a store from the lake,
then registers the store so it can be run on. No network: the lake is a local folder, HTTP is faked."""
import shutil
import time
from pathlib import Path

import pandas as pd
import pytest

from tests.data.test_fetch import FX, fake_lake  # noqa: F401  (fixture)


def _fake_http(url, params):
    if "fred" in url:
        return {"observations": [{"date": "2025-12-05", "value": "3.62"}]}
    if url.endswith("/dividends"):
        return {"dividends": [{"ex_date": "2024-12-20", "amount": "1.966"}, {"ex_date": "2025-09-19", "amount": "1.831"},
                              {"ex_date": "2025-06-20", "amount": "1.761"}, {"ex_date": "2025-03-21", "amount": "1.696"}]}
    if params["interval"] == "1day":
        return {"values": [{"datetime": "2025-12-05", "open": 1, "high": 1, "low": 1, "close": 683.0, "volume": 1},
                           {"datetime": "2025-12-08", "open": 1, "high": 1, "low": 1, "close": 683.5, "volume": 1}]}
    b = pd.read_csv(FX / "ext_spy_1min_20251208.csv")
    a, e = pd.Timestamp(params["start_date"]), pd.Timestamp(params["end_date"])
    b = b[(pd.to_datetime(b.datetime) >= a) & (pd.to_datetime(b.datetime) <= e)]
    return {"values": b.astype(str).to_dict("records")} if len(b) else {"status": "error", "message": "No data is available"}


@pytest.fixture
def client(tmp_path, fake_lake, monkeypatch):  # noqa: F811
    from fastapi.testclient import TestClient
    from optbt.data.fetch import lake
    from optbt.web.app import Workspace, create_app
    from optbt.web.data_jobs import DataLoader
    for k in ("RCLONE_CONFIG_B64", "TWELVE_DATA_API_KEY", "FRED_API_KEY"):
        monkeypatch.setenv(k, "x")
    ws = Workspace({}, str(tmp_path / "runs"), str(tmp_path / "reports"))
    dl = DataLoader(ws, str(tmp_path / "data"), http_get=_fake_http,
                    lake_factory=lambda: lake.MeridiumLake(lake.LocalRemote(str(fake_lake)), ["state/journal.json"]))
    return TestClient(create_app(ws, dl))


def _wait(client, jid, timeout=60):
    t0 = time.time()
    while time.time() - t0 < timeout:
        j = client.get(f"/api/data/jobs/{jid}").json()
        if j["state"] != "running":
            return j
        time.sleep(0.2)
    raise TimeoutError


def test_status_reports_only_booleans(client):
    s = client.get("/api/data/status").json()
    assert s["secrets"] == {"meridium": True, "twelve_data": True, "fred": True}
    assert "x" not in str(s)


def test_load_builds_and_registers_store(client):
    r = client.post("/api/data/load", json={"underlying": "SPY", "start": "2025-12-08", "end": "2025-12-08",
                                            "clocks": ["daily", "all"]})
    assert r.status_code == 200, r.text
    j = _wait(client, r.json()["id"])
    assert j["state"] == "done", j["log"]
    assert j["result"]["days"] == ["2025-12-08"] and j["result"]["store"] == "SPY-20251208-20251208"
    s = {x["name"]: x for x in client.get("/api/stores").json()}
    assert {"daily", "all"} <= {c["clock"] for c in s["SPY-20251208-20251208"]["clocks"]}
    assert s["SPY-20251208-20251208"]["has_market"]


def test_load_rejects_bad_request(client):
    r = client.post("/api/data/load", json={"underlying": "SPY", "start": "2025-12-09", "end": "2025-12-01"})
    assert r.status_code == 400 and r.json()["field"] == "end"
    r = client.post("/api/data/load", json={"underlying": "SPY", "start": "2025-12-01", "end": "2025-12-02",
                                            "clocks": ["5m"]})
    assert r.status_code == 400 and r.json()["field"] == "clocks"


def test_missing_secret_is_reported(client, monkeypatch):
    monkeypatch.delenv("FRED_API_KEY")
    r = client.post("/api/data/load", json={"underlying": "SPY", "start": "2025-12-08", "end": "2025-12-08"})
    assert r.status_code == 400 and "FRED_API_KEY" in r.json()["error"]
