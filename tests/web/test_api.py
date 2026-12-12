"""API over the real CBOE store (skipped when the store is not built)."""
import pytest

from tests.web.test_spec import BASE


@pytest.fixture(scope="module")
def client(store_root, tmp_path_factory):
    from fastapi.testclient import TestClient
    from optbt.web.app import Workspace, create_app
    t = tmp_path_factory.mktemp("web")
    ws = Workspace({"cboe": str(store_root)}, str(t / "runs"), str(t / "reports"))
    return TestClient(create_app(ws))


def test_stores_lists_clocks(client):
    s = client.get("/api/stores").json()
    assert s[0]["name"] == "cboe" and {"daily", "all"} <= {c["clock"] for c in s[0]["clocks"]}


def test_run_overlay_and_compare(client):
    req = {"store": "cboe", "clock": "daily", "mode": "overlay", "name": "body40 wings15", "spec": BASE,
           "start": "2021-01-01", "end": "2022-12-31"}
    a = client.post("/api/run", json=req)
    assert a.status_code == 200, a.text
    j = a.json()
    m = j["metrics"]
    assert {"cagr", "sharpe", "vol", "max_dd", "trades"} <= set(m) and m["trades"] > 0 and j["violations"] == []
    assert j["id"] == "body40-wings15-v1" and len(j["series"]["equity"]) == len(j["series"]["dates"])
    b = client.post("/api/run", json=dict(req, mode="standalone"))
    assert b.json()["id"] == "body40-wings15-v2"  # never overwrites
    assert {r["id"] for r in client.get("/api/runs").json()} >= {"body40-wings15-v1", "body40-wings15-v2"}
    rep = client.post("/api/report", json={"ids": ["body40-wings15-v1", "body40-wings15-v2"], "title": "test"})
    assert rep.status_code == 200 and rep.json()["file"] == "test-v1.html"
    html = client.get(rep.json()["url"]).text
    assert "SPY + overlay" in html and "body40 wings15" in html


def test_bad_spec_returns_field(client):
    r = client.post("/api/run", json={"store": "cboe", "clock": "daily", "spec": dict(BASE, hedge="hourly")})
    assert r.status_code == 400 and r.json()["field"] == "hedge"


def test_unknown_store(client):
    r = client.post("/api/run", json={"store": "nope", "clock": "daily", "spec": BASE})
    assert r.status_code == 400 and r.json()["field"] == "store"
