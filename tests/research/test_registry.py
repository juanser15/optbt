import json

import pandas as pd
import pytest

import optbt.engine.loop as loop
from optbt.engine.loop import run
from optbt.research.registry import Registry, RegistryError
from optbt.spec.strategy import Contracts, FromSchedule, Leg, RollDates, Strategy

SCHED = RollDates(("2015-03-02", "2015-04-01"), ("2015-06-19", "2015-07-17"))
CV = "abc1234"


@pytest.fixture(autouse=True)
def _clean_code(monkeypatch):
    monkeypatch.setattr(loop, "code_version", lambda: CV)


def _s(delta=-0.10):
    return Strategy("SPY", SCHED, (Leg("P", delta=delta),), FromSchedule(), Contracts(1))


def _pre(reg, name, s, st, mk, crit=None, **kw):
    return reg.preregister(name, s, "h", {"ann_ret": [">=", -0.01]} if crit is None else crit, st, mk, **kw)


def test_prereg_records_versions_then_complete(tmp_path, daily_store, legacy_market):
    reg = Registry(tmp_path / "r.jsonl")
    p = _pre(reg, "p10", _s(), daily_store, legacy_market)
    assert p["code_version"] == CV and p["data_version"] == daily_store.data_version
    assert p["market_version"] == legacy_market.version and p["window"] == [None, None]
    assert p["close_at_end"] is True and p["clock"] == daily_store.clock
    e = reg.complete("p10", run(_s(), daily_store, legacy_market), {"ann_ret": -0.005})
    assert e["status"] == "done" and e["passed"] is True and e["config_hash"] == _s().config_hash()
    assert list(Registry(tmp_path / "r.jsonl").table().status) == ["pending", "done"]


def test_registry_evaluates_criteria(tmp_path, daily_store, legacy_market):
    reg = Registry(tmp_path / "r.jsonl")
    res = run(_s(), daily_store, legacy_market)
    _pre(reg, "a", _s(), daily_store, legacy_market, start=None)
    assert reg.complete("a", res, {"ann_ret": -0.02})["passed"] is False
    with pytest.raises(TypeError):
        reg.complete("a", res, {"ann_ret": 0.0}, passed=True)
    with pytest.raises(ValueError, match="operator"):
        _pre(reg, "bad", _s(-0.05), daily_store, legacy_market, crit={"x": ["=>", 0]})
    _pre(reg, "m", _s(-0.25), daily_store, legacy_market)
    with pytest.raises(KeyError, match="ann_ret"):
        reg.complete("m", run(_s(-0.25), daily_store, legacy_market), {"other": 1.0})


def test_complete_is_once(tmp_path, daily_store, legacy_market):
    reg = Registry(tmp_path / "r.jsonl")
    res = run(_s(), daily_store, legacy_market)
    _pre(reg, "p10", _s(), daily_store, legacy_market)
    reg.complete("p10", res, {"ann_ret": 0.0})
    with pytest.raises(ValueError, match="already completed"):
        reg.complete("p10", res, {"ann_ret": 0.0})


def test_complete_checks_the_result_not_the_caller(tmp_path, daily_store, legacy_market):
    reg = Registry(tmp_path / "r.jsonl")
    _pre(reg, "p10", _s(), daily_store, legacy_market)
    with pytest.raises(ValueError, match="config_hash"):
        reg.complete("p10", run(_s(-0.05), daily_store, legacy_market), {"ann_ret": 0.0})
    res = run(_s(), daily_store, legacy_market)
    for k in ("data_version", "market_version", "code_version", "window", "close_at_end", "clock"):
        bad = type(res)(**{**res.__dict__, "meta": {**res.meta, k: "zzz"}})
        with pytest.raises(ValueError, match=k):
            reg.complete("p10", bad, {"ann_ret": 0.0})
    with pytest.raises(ValueError, match="window"):
        reg.complete("p10", run(_s(), daily_store, legacy_market, start="2015-03-02"), {"ann_ret": 0.0})
    with pytest.raises(ValueError, match="close_at_end"):
        reg.complete("p10", run(_s(), daily_store, legacy_market, close_at_end=False), {"ann_ret": 0.0})


def test_prereg_refuses_dirty_code_and_duplicates(tmp_path, daily_store, legacy_market, monkeypatch):
    reg = Registry(tmp_path / "r.jsonl")
    monkeypatch.setattr(loop, "code_version", lambda: CV + "-dirty")
    with pytest.raises(ValueError, match="dirty"):
        _pre(reg, "p10", _s(), daily_store, legacy_market)
    monkeypatch.setattr(loop, "code_version", lambda: CV)
    _pre(reg, "p10", _s(), daily_store, legacy_market)
    with pytest.raises(ValueError, match="already"):
        _pre(reg, "p10", _s(-0.05), daily_store, legacy_market)
    with pytest.raises(ValueError, match="identical"):  # same experiment under a new name
        _pre(reg, "p10_again", _s(), daily_store, legacy_market)
    _pre(reg, "p10_2015", _s(), daily_store, legacy_market, start="2015-03-02")  # a different window is a new test


def test_hash_chain_detects_tampering(tmp_path, daily_store, legacy_market):
    path = tmp_path / "r.jsonl"
    reg = Registry(path)
    res = run(_s(), daily_store, legacy_market)
    _pre(reg, "p10", _s(), daily_store, legacy_market)
    reg.complete("p10", res, {"ann_ret": -0.005})
    reg.posthoc("p05", run(_s(-0.05), daily_store, legacy_market), {"ann_ret": 0.1}, note="found after")
    assert Registry(path).verify() == 3
    lines = path.read_text().splitlines()
    e = json.loads(lines[1])
    e["metrics"]["ann_ret"] = 0.5
    path.write_text("\n".join([lines[0], json.dumps(e), lines[2]]) + "\n")
    with pytest.raises(RegistryError, match="line 2"):
        Registry(path).verify()
    with pytest.raises(RegistryError):
        Registry(path).table()
    path.write_text("\n".join([lines[0], lines[2]]) + "\n")  # a deleted line breaks the chain too
    with pytest.raises(RegistryError, match="line 2"):
        Registry(path).verify()


def test_posthoc_uses_result_meta_and_unique_names(tmp_path, daily_store, legacy_market):
    reg = Registry(tmp_path / "r.jsonl")
    res = run(_s(-0.05), daily_store, legacy_market)
    e = reg.posthoc("p05", res, {"x": 1.0}, note="n")
    assert e["tag"] == "posthoc" and e["config_hash"] == _s(-0.05).config_hash() and e["code_version"] == CV
    with pytest.raises(ValueError, match="already"):
        reg.posthoc("p05", res, {"x": 1.0})


def test_complete_requires_prereg(tmp_path, daily_store, legacy_market):
    with pytest.raises(KeyError):
        Registry(tmp_path / "r.jsonl").complete("nope", run(_s(), daily_store, legacy_market), {})


def test_window_recorded_in_run_meta(daily_store, legacy_market):
    assert run(_s(), daily_store, legacy_market, start="2015-03-02").meta["window"] == ["2015-03-02", None]
    assert run(_s(), daily_store, legacy_market).meta["window"] == [None, None]
