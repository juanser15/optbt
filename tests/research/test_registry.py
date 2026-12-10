import pandas as pd
import pytest

from optbt.engine.loop import run
from optbt.research.registry import Registry
from optbt.spec.strategy import Contracts, FromSchedule, Leg, RollDates, Strategy

SCHED = RollDates(("2015-03-02", "2015-04-01"), ("2015-06-19", "2015-07-17"))


def _s(delta=-0.10):
    return Strategy("SPY", SCHED, (Leg("P", delta=delta),), FromSchedule(), Contracts(1))


def test_prereg_then_complete(tmp_path, daily_store, legacy_market):
    reg = Registry(tmp_path / "runs.jsonl")
    reg.preregister("p10", _s(), "10d put costs < 1%/yr", {"ann_ret": ">= -0.01"})
    res = run(_s(), daily_store, legacy_market)
    e = reg.complete("p10", _s(), res, {"ann_ret": -0.005})
    assert e["tag"] == "prereg" and e["status"] == "done" and e["config_hash"] == _s().config_hash()
    assert {"data_version", "market_version", "code_version"} <= set(e)
    t = Registry(tmp_path / "runs.jsonl").table()
    assert list(t.status) == ["pending", "done"] and list(t.name) == ["p10", "p10"]


def test_complete_requires_prereg(tmp_path, daily_store, legacy_market):
    reg = Registry(tmp_path / "runs.jsonl")
    with pytest.raises(KeyError):
        reg.complete("nope", _s(), run(_s(), daily_store, legacy_market), {})


def test_config_must_match_registration(tmp_path, daily_store, legacy_market):
    reg = Registry(tmp_path / "runs.jsonl")
    reg.preregister("p10", _s(), "h", {})
    with pytest.raises(ValueError, match="config_hash"):
        reg.complete("p10", _s(-0.05), run(_s(-0.05), daily_store, legacy_market), {})


def test_no_double_prereg_and_posthoc_tag(tmp_path, daily_store, legacy_market):
    reg = Registry(tmp_path / "runs.jsonl")
    reg.preregister("p10", _s(), "h", {})
    with pytest.raises(ValueError, match="already"):
        reg.preregister("p10", _s(), "h2", {})
    e = reg.posthoc("p05", _s(-0.05), run(_s(-0.05), daily_store, legacy_market), {"x": 1}, note="found after")
    assert e["tag"] == "posthoc" and reg.table().tag.tolist()[-1] == "posthoc"
