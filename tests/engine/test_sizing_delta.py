import pandas as pd
import pytest

from optbt.engine.loop import run
from optbt.spec.strategy import Delta, FromSchedule, Leg, RollDates, Strategy

SCHED = RollDates(("2015-03-02", "2015-04-01"), ("2015-04-17", "2015-05-15"))


@pytest.mark.parametrize("leg", [Leg("C", delta=0.35), Leg("P", delta=-0.35), Leg("C", delta=0.10)])
def test_delta_sizing_matches_one_share_of_delta_per_share_of_notional(leg, daily_store, legacy_market):
    s = Strategy("SPY", SCHED, (leg,), FromSchedule(), Delta(1.0))
    assert not s.is_static()
    res = run(s, daily_store, legacy_market, end="2015-05-01")
    op = res.ledger[res.ledger.reason == "open"]
    assert len(op) == 2 and (op.qty > 0).all()
    for r in op.itertuples():
        cs = daily_store.series(r.expiry, r.type, r.strike)
        d = cs.delta[cs.at(daily_store.ts_index(r.ts))]
        assert abs(r.qty * d) == pytest.approx(1.0, abs=1e-9)


def test_delta_sizing_scales_with_frac(daily_store, legacy_market):
    a = run(Strategy("SPY", SCHED, (Leg("C", delta=0.35),), FromSchedule(), Delta(1.0)), daily_store, legacy_market,
            end="2015-05-01")
    b = run(Strategy("SPY", SCHED, (Leg("C", delta=0.35),), FromSchedule(), Delta(0.5)), daily_store, legacy_market,
            end="2015-05-01")
    pd.testing.assert_series_equal(b.ledger.qty * 2, a.ledger.qty, check_names=False)
