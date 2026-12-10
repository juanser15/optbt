import numpy as np
import pandas as pd

from optbt.engine.fastpath import run_static
from optbt.engine.loop import run
from optbt.spec.strategy import Contracts, Costs, FromSchedule, Leg, RollDates, Strategy

ZERO = Costs(spread_frac=0.0, per_contract=0.0, stock_per_share=0.0, stock_half_spread=False)
# short ATM call written 2012-08-17 (expiry 2012-09-22); SPY rallies, ex-dividend 2012-09-21 = the roll Friday
SCHED = RollDates(("2012-08-17", "2012-09-21"), ("2012-09-22", "2012-10-20"))


def _s(qty=-1):
    return Strategy("SPY", SCHED, (Leg("C", moneyness=1.0, qty=qty),), FromSchedule(), Contracts(1), costs=ZERO)


def test_itm_call_is_exercised_before_the_ex_date(daily_store, legacy_market):
    res = run(_s(), daily_store, legacy_market, end="2012-10-05", engine="loop")
    ex = res.ledger[res.ledger.reason == "exercise"]
    assert list(ex.ts) == [pd.Timestamp("2012-09-20 15:30")]
    r = ex.iloc[0]
    S = legacy_market.spot("2012-09-20 15:30")
    assert r.price == max(S - r.strike, 0.0) > 0 and r.cost == 0.0
    # the exercised call is gone: no settlement or close for it afterwards
    later = res.ledger[(res.ledger.ts > r.ts) & (res.ledger.strike == r.strike) & (res.ledger.expiry == r.expiry)]
    assert later.empty
    assert (res.events.kind == "early_exercise").sum() == 1


def test_no_exercise_flag_on_a_book_opened_after_the_ex_date(daily_store, legacy_market):
    res = run(_s(), daily_store, legacy_market, end="2012-10-05", engine="loop")
    fl = res.events[res.events.kind == "early_exercise_risk"]
    assert not (fl.ts == pd.Timestamp("2012-09-21 15:30")).any()


def test_fast_path_matches_loop_with_exercise(daily_store, legacy_market):
    for q in (-1, 1):
        a = run(_s(q), daily_store, legacy_market, end="2012-10-05", engine="loop")
        b = run_static(_s(q), daily_store, legacy_market, end="2012-10-05")
        assert np.allclose(a.daily.ret, b.daily.ret, atol=1e-12, rtol=0)
        pd.testing.assert_frame_equal(a.ledger.reset_index(drop=True), b.ledger.reset_index(drop=True),
                                      check_dtype=False)
