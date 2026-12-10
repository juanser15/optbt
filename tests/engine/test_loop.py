import numpy as np
import pandas as pd
import pytest

from optbt.engine.loop import run
from optbt.spec.strategy import Contracts, FromSchedule, Leg, RollDates, Strategy

TS_LEGS = {
    "P10": (Leg("P", delta=-0.10),),
    "BX13": (Leg("P", delta=-0.35, qty=-1), Leg("P", delta=-0.10, qty=3)),
    "ZCV1": (Leg("P", delta=-0.35, qty=-1), Leg("C", delta=0.35, qty=-1), Leg("P", delta=-0.10, qty="zero_premium"),
             Leg("C", delta=0.10, qty="zero_premium")),
}


def _strat(legs, schedule):
    return Strategy("SPY", schedule, legs, FromSchedule(), Contracts(1))


@pytest.mark.parametrize("name", ["P10", "BX13", "ZCV1"])
def test_golden_ts_hold(name, golden, daily_store, legacy_market, rolls):
    res = run(_strat(TS_LEGS[name], rolls), daily_store, legacy_market)
    assert abs(res.daily.ret.sum() - golden[f"ts_{name}_hold_sum_ret"]) < 1e-9
    assert res.qa["skipped_rolls"] == 0
    assert set(res.meta) >= {"data_version", "config_hash", "code_version"}


def test_pnl_identity_and_ledger(daily_store, legacy_market, rolls):
    res = run(_strat(TS_LEGS["P10"], rolls), daily_store, legacy_market)
    d = res.daily
    assert np.allclose(d.pnl, d.opt_pnl - d.opt_cost + d.stk_pnl - d.stk_cost, atol=1e-9)
    assert (d.opt_cost >= 0).all() and res.ledger.price.notna().all()
    assert len(res.ledger) == 2 * 137  # open + close per roll, one leg
    assert np.isclose(res.ledger.cost.sum(), d.opt_cost.sum())


def test_skip_roll_on_missing_quote(daily_store, legacy_market):
    sched = RollDates(("2015-03-02", "2015-04-01", "2015-05-01"), ("2015-06-20", "2015-06-19", "2015-07-17"))  # 06-20 not listed
    res = run(_strat(TS_LEGS["P10"], sched), daily_store, legacy_market)
    ev = res.events
    assert list(ev[ev.kind == "skip_roll"].ts) == [pd.Timestamp("2015-03-02 15:30")]
    assert res.qa["skipped_rolls"] == 1
    flat = res.daily.loc[:"2015-04-01 15:29"]
    assert (flat.opt_pnl == 0).all() and (flat.opt_cost == 0).all()
    assert res.daily.loc["2015-04-01 15:30", "opt_cost"] > 0


def test_expiry_settlement(daily_store, legacy_market):
    sched = RollDates(("2015-01-02", "2015-02-02"), ("2015-01-17", "2015-04-17"))
    res = run(_strat(TS_LEGS["P10"], sched), daily_store, legacy_market, end="2015-03-31")
    ev = res.events[res.events.kind == "expiry_settle"]
    assert list(ev.ts) == [pd.Timestamp("2015-01-16 15:30")]
    assert res.qa["expiry_settles"] == 1
    led = res.ledger[res.ledger.reason == "expiry"].iloc[0]
    spot = legacy_market.spot("2015-01-16 15:30")
    assert led.price == max(led.strike - spot, 0.0) and led.cost == 0.0
    after = res.daily.loc["2015-01-20":"2015-02-02 15:00"]
    assert (after.opt_pnl == 0).all() and (after.opt_cost == 0).all()
    # no exit trade on the next roll for the settled book: only the new position's entry cost
    assert res.daily.loc["2015-02-02 15:30", "opt_cost"] == pytest.approx(res.ledger[res.ledger.ts == pd.Timestamp("2015-02-02 15:30")].cost.sum())


def test_early_exercise_flag(daily_store, legacy_market):
    # short 35-delta April call sold 2013-01-02 (SPY ~146) is deep ITM before the 2013-03-15 ex-dividend date:
    # its time value (0.035) is below the dividend (0.694), so it is assigned at intrinsic on 2013-03-14
    sched = RollDates(("2013-01-02", "2013-04-01"), ("2013-04-20", "2013-07-20"))
    res = run(_strat((Leg("C", delta=0.35, qty=-1),), sched), daily_store, legacy_market)
    ex = res.events[res.events.kind == "early_exercise"]
    assert list(ex.ts) == [pd.Timestamp("2013-03-14 15:30")] and res.qa["early_exercises"] == 1
    assert res.qa["early_exercise_flags"] == (res.events.kind == "early_exercise_risk").sum()


def test_meta_tracks_market_inputs_and_run_options(daily_store, legacy_market, store_root, rolls):
    from optbt.data.market import MarketData
    plain = MarketData(str(store_root), clock="daily")
    s = _strat(TS_LEGS["P10"], rolls)
    a, b = run(s, daily_store, legacy_market), run(s, daily_store, plain, close_at_end=False)
    assert a.meta["market_version"] != b.meta["market_version"]
    assert a.meta["close_at_end"] is True and b.meta["close_at_end"] is False
    assert a.meta["engine"] in ("fast", "loop")
    assert a.meta["code_version"].endswith("-dirty") or len(a.meta["code_version"]) >= 7


@pytest.mark.parametrize("kw", [
    dict(hooks={"on_roll": print}),
    dict(signals={"term": "TermRatio"}),
    dict(rules=(__import__("optbt.spec.rules", fromlist=["GainTrigger"]).GainTrigger(restrike=False),)),
])
def test_unwired_spec_fields_raise(kw, daily_store, legacy_market, rolls):
    s = Strategy("SPY", rolls, TS_LEGS["P10"], FromSchedule(), Contracts(1), **kw)
    with pytest.raises(NotImplementedError):
        run(s, daily_store, legacy_market)


def test_monthly_time_other_than_clock_raises(daily_store, legacy_market):
    from optbt.spec.strategy import Monthly, NearestMonthly
    s = Strategy("SPY", Monthly(time="10:30"), TS_LEGS["P10"], NearestMonthly(35), Contracts(1))
    with pytest.raises(NotImplementedError):
        run(s, daily_store, legacy_market)
