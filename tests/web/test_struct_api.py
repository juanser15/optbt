import time

import pytest
from fastapi.testclient import TestClient

from optbt.web.app import Workspace, create_app
from optbt.web.struct_api import StructWorkspace
from tests.structures.test_structure_engine import CONDOR, FLAT, Source


@pytest.fixture
def client(tmp_path):
    s = Source([FLAT] * 6, [5000.0, 5000, 5100, 5000, 5000, 5000]); s.root, s.kind, s.label = "SPXW", "minute", "toy"
    st = StructWorkspace(str(tmp_path / "st"), "", sources={"minute:SPXW": s})
    return TestClient(create_app(Workspace({}, str(tmp_path / "r"), str(tmp_path / "p")), st=st))


def _run(c, **kw):
    j = c.post("/api/st/run", json=dict(source="minute:SPXW", name="Condor 1", spec=dict(legs=CONDOR, size=dict(kind="max_loss", value=1)), **kw)).json()
    while j["status"] == "running":
        time.sleep(.02); j = c.get(f"/api/st/jobs/{j['id']}").json()
    return j


def test_run_result_drop_and_csv(client):
    assert client.get("/api/st/info").json()["sources"][0]["days"] == 6
    j = _run(client); assert j["status"] == "done", j
    r = client.get(f"/api/st/runs/{j['run_id']}?drop=1").json()
    assert r["summary"]["trades"] == 6 and r["worst"][0]["entry"] == "2026-01-28" and r["worst"][0]["events"] == "FOMC"
    assert r["ex"]["trades"] == 5 and r["ex"]["cagr"] > 0 > r["summary"]["cagr"]
    assert r["events"]["FOMC"]["full_losses"] == 1
    csv = client.get(f"/api/st/runs/{j['run_id']}/trades.csv").text.splitlines()
    assert len(csv) == 7 and "10:30" in csv[1]
    assert _run(client)["run_id"].endswith("-v2") and len(client.get("/api/st/runs").json()) == 2


def test_errors_name_the_field(client):
    r = client.post("/api/st/run", json=dict(source="minute:SPXW", spec=dict(legs=[])))
    assert r.status_code == 400 and r.json()["field"] == "legs"
    assert client.post("/api/st/run", json=dict(source="x", spec={})).json()["field"] == "source"
    assert client.get("/api/st/runs/nope").status_code == 404


def _sweep(c, **kw):
    r = c.post("/api/st/sweep", json=dict(dict(source="minute:SPXW", name="S 1", spec=dict(legs=CONDOR, size=dict(kind="max_loss", value=1)), axes=[dict(key="wing", values="5, 10"), dict(key="stop_loss", values="0 1")]), **kw))
    j = r.json()
    while j.get("status") == "running":
        time.sleep(.02); j = c.get(f"/api/st/jobs/{j['id']}").json()
    return r, j


def test_sweep_matches_a_single_run_and_is_kept(client):
    _, j = _sweep(client); assert j["status"] == "done", j
    s = client.get(f"/api/st/sweeps/{j['sweep_id']}").json()
    assert len(s["rows"]) == 4 and s["days"] == 6
    one = client.get(f"/api/st/runs/{_run(client)['run_id']}").json()["summary"]
    row = next(r for r in s["rows"] if r["values"] == dict(wing=10, stop_loss=0))
    assert row["cagr"] == pytest.approx(one["cagr"]) and row["trades"] == one["trades"]
    assert len(client.get(f"/api/st/sweeps/{s['id']}/table.csv").text.splitlines()) == 5
    assert len(client.get("/api/st/sweeps").json()) == 1 and len(client.get("/api/st/runs").json()) == 1
    r, j = _sweep(client, axes=[dict(key="wing", values="x")]); assert r.status_code == 400 and j["field"] == "sweep"


def test_pdf_report_in_both_languages_and_with_a_comparison(client):
    a, b = _run(client)["run_id"], _run(client)["run_id"]
    for q in ("", "?lang=en", f"?lang=es&compare={b}"):
        r = client.get(f"/api/st/runs/{a}/report.pdf{q}")
        assert r.status_code == 200 and r.content[:5] == b"%PDF-" and r.content.count(b"/Type /Page ") + r.content.count(b"/Type /Page\n") == 2
    assert client.get("/api/st/runs/nope/report.pdf").status_code == 404
