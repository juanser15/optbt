from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from optbt.data.market import MarketData
from optbt.data.store import ChainStore
from optbt.engine.fastpath import run_static, unit_aggregates
from optbt.engine.loop import run
from optbt.spec.strategy import Contracts, FromSchedule, Hedge, Leg, RollDates, Strategy

LEGACY4 = Path(__file__).resolve().parents[2] / "store_legacy4"
V1 = (Leg("P", delta=-0.35, qty=-1), Leg("C", delta=0.35, qty=-1), Leg("P", delta=-0.10, qty=3), Leg("C", delta=0.10, qty=2))
CASES = {"P10": (Leg("P", delta=-0.10),), "STR10": (Leg("P", delta=-0.10), Leg("C", delta=0.10)), "3P2C": V1}


@pytest.mark.parametrize("name", list(CASES))
@pytest.mark.parametrize("hedge", ["none", "daily"])
def test_fastpath_equals_loop(name, hedge, daily_store, legacy_market, rolls):
    s = Strategy("SPY", rolls, CASES[name], FromSchedule(), Contracts(1), hedge=Hedge(mode=hedge))
    a = run(s, daily_store, legacy_market, engine="loop")
    b = run_static(s, daily_store, legacy_market)
    assert a.daily.index.equals(b.daily.index)
    assert np.allclose(a.daily.ret, b.daily.ret, atol=1e-12, rtol=0)
    assert np.allclose(a.daily.pnl, b.daily.pnl, atol=1e-9, rtol=0)
    assert a.qa["rebalances"] == b.qa["rebalances"] and a.qa["expiry_settles"] == b.qa["expiry_settles"]
    assert len(a.ledger) == len(b.ledger) and np.isclose(a.ledger.cost.sum(), b.ledger.cost.sum(), atol=1e-9)


def test_fastpath_handles_skip_and_expiry(daily_store, legacy_market):
    sched = RollDates(("2015-01-02", "2015-02-02", "2015-03-02", "2015-04-01"),
                      ("2015-01-17", "2015-04-17", "2015-06-20", "2015-07-17"))
    s = Strategy("SPY", sched, CASES["STR10"], FromSchedule(), Contracts(2))
    a, b = run(s, daily_store, legacy_market, engine="loop"), run_static(s, daily_store, legacy_market)
    assert a.qa["skipped_rolls"] == b.qa["skipped_rolls"] == 1 and a.qa["expiry_settles"] == b.qa["expiry_settles"] == 2
    assert np.allclose(a.daily.ret, b.daily.ret, atol=1e-12, rtol=0)


def test_auto_dispatch_uses_fastpath(daily_store, legacy_market, rolls):
    s = Strategy("SPY", rolls, CASES["P10"], FromSchedule(), Contracts(1))
    assert run(s, daily_store, legacy_market).meta["engine"] == "fast"


def test_unit_aggregates_are_reused_across_weights(daily_store, legacy_market, rolls):
    s1 = Strategy("SPY", rolls, V1, FromSchedule(), Contracts(1))
    s2 = Strategy("SPY", rolls, tuple(Leg(l.type, delta=l.delta, qty=q) for l, q in zip(V1, (-1, -1, 1, 1))),
                  FromSchedule(), Contracts(1))
    assert unit_aggregates(s1, daily_store, legacy_market) is unit_aggregates(s2, daily_store, legacy_market)


# daily: hedge mechanics are proven exact in test_hedge; the residual (~3.6e-4) is the v1-input quirk scaled by 3:2
@pytest.mark.parametrize("mode,tol", [("none", 1e-6), ("daily", 5e-4)])
def test_golden_sweep_3P2C(mode, tol, golden, spyth_root, rolls, legacy_div_adjust):
    """Ratio sweep 3P:2C on the v1 4-leg input; tolerance as for the v1 goldens (see test_hedge.V1_INPUT_TOL)."""
    if not (LEGACY4 / "underlying=SPY").exists():
        pytest.skip("store_legacy4 not built")
    st = ChainStore(str(LEGACY4), clock="all")
    sn = pd.read_parquet(spyth_root / "snapshots.parquet")
    sn.index = pd.to_datetime(sn.index)
    mk = MarketData(str(LEGACY4), clock="all", spot_override=sn[sn.spot_source == "parity"].S, override_source="parity_legacy")
    hedge = {"none": "none", "daily": "daily"}[mode]
    res = run_static(Strategy("SPY", rolls, V1, FromSchedule(), Contracts(1), hedge=Hedge(mode=hedge)), st, mk)
    d = res.daily.ret.groupby(res.daily.index.normalize()).sum()
    adj = legacy_div_adjust(res, mk) if mode != "none" else 0.0
    assert abs((d.sum() - adj) / len(d) * 252 - golden[f"sw_3P2C_{mode}_ann_pnl"]) < tol


def test_fastpath_flags_match_loop(daily_store, legacy_market):
    sched = RollDates(("2013-01-02", "2013-04-01"), ("2013-04-20", "2013-07-20"))
    s = Strategy("SPY", sched, (Leg("C", delta=0.35, qty=-1),), FromSchedule(), Contracts(1))
    a, b = run(s, daily_store, legacy_market, engine="loop"), run_static(s, daily_store, legacy_market)
    ka, kb = (x.events[x.events.kind.isin(["early_exercise", "early_exercise_risk"])] for x in (a, b))
    pd.testing.assert_frame_equal(ka.reset_index(drop=True), kb.reset_index(drop=True))
    assert len(ka) >= 1 and a.qa["early_exercise_flags"] == b.qa["early_exercise_flags"]
    assert a.qa["early_exercises"] == b.qa["early_exercises"] == 1
    assert a.qa["stale_marks"] == b.qa["stale_marks"] and a.qa["stub_marks"] == b.qa["stub_marks"]


def test_auto_dispatch_respects_bs_hedge_delta(daily_store, legacy_market, rolls):
    s = Strategy("SPY", rolls, CASES["P10"], FromSchedule(), Contracts(1), hedge=Hedge(mode="daily", delta="bs"))
    a, b = run(s, daily_store, legacy_market, engine="loop"), run(s, daily_store, legacy_market)
    assert b.meta["engine"] == "loop"
    assert np.allclose(a.daily.ret, b.daily.ret, atol=1e-12, rtol=0) and a.qa["rebalances"] == b.qa["rebalances"]


def test_staleness_breaches_flagged_identically(daily_store, legacy_market, rolls):
    s = Strategy("SPY", rolls, CASES["STR10"], FromSchedule(), Contracts(1), max_stale=0)
    a, b = run(s, daily_store, legacy_market, engine="loop"), run_static(s, daily_store, legacy_market)
    assert a.qa["staleness_breaches"] == b.qa["staleness_breaches"] == a.qa["stale_marks"] > 0
    assert (a.events.kind == "stale_breach").sum() == a.qa["staleness_breaches"]


def test_in_position_matches_between_engines(daily_store, legacy_market):
    sched = RollDates(("2015-03-02", "2015-09-01"), ("2015-04-17", "2015-10-16"))  # flat 2015-04-17 .. 2015-09-01
    s = Strategy("SPY", sched, (Leg("P", delta=-0.10),), FromSchedule(), Contracts(1))
    a, b = run(s, daily_store, legacy_market, engine="loop"), run(s, daily_store, legacy_market, engine="fast")
    pa, pb = a.extra["in_position"], b.extra["in_position"]
    pd.testing.assert_series_equal(pa, pb)
    assert pa.dtype == bool and not pa.loc["2015-03-02"].any()  # nothing is held into the opening snapshot
    assert pa.loc["2015-03-03":"2015-04-16"].all() and not pa.loc["2015-04-20":"2015-09-01"].any()
    assert pa.loc["2015-09-02":"2015-10-15"].all()


def test_unit_cache_is_keyed_by_market_content(daily_store, legacy_market):
    import copy
    from optbt.engine.fastpath import _key
    s = Strategy("SPY", RollDates(("2015-03-02",), ("2015-04-17",)), (Leg("P", delta=-0.10),), FromSchedule(),
                 Contracts(1))
    twin = copy.copy(legacy_market)  # same content, different object
    assert _key(s, twin, None, None, True) == _key(s, legacy_market, None, None, True)
    assert unit_aggregates(s, daily_store, twin) is unit_aggregates(s, daily_store, legacy_market)
