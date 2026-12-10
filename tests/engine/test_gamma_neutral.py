import pytest

from optbt.engine.loop import run
from optbt.spec.strategy import Contracts, FromSchedule, Leg, RollDates, Strategy

SCHED = RollDates(("2015-03-02",), ("2015-04-17",))


def _book_gamma(res, store):
    op = res.ledger[res.ledger.reason == "open"]
    g = 0.0
    for r in op.itertuples():
        cs = store.series(r.expiry, r.type, r.strike)
        g += r.qty * cs.gamma[cs.at(store.ts_index(r.ts))]
    return g, op


def test_gamma_neutral_collar_buys_more_puts_than_calls(daily_store, legacy_market):
    legs = (Leg("C", delta=0.25, qty=-1), Leg("P", delta=-0.25, qty="gamma_neutral"))
    s = Strategy("SPY", SCHED, legs, FromSchedule(), Contracts(1))
    assert not s.is_static()
    res = run(s, daily_store, legacy_market, end="2015-04-10")
    g, op = _book_gamma(res, daily_store)
    assert g == pytest.approx(0.0, abs=1e-12)
    put = op[op.type == "P"].qty.iloc[0]
    assert put > 1.0  # same delta, higher put IV -> less gamma per put -> more puts


def test_gamma_neutral_backspread(daily_store, legacy_market):
    legs = (Leg("P", delta=-0.50, qty=-1), Leg("P", delta=-0.25, qty="gamma_neutral"))
    res = run(Strategy("SPY", SCHED, legs, FromSchedule(), Contracts(1)), daily_store, legacy_market, end="2015-04-10")
    g, op = _book_gamma(res, daily_store)
    assert g == pytest.approx(0.0, abs=1e-12) and op.qty.iloc[1] > 1.0


def test_gamma_neutral_needs_exactly_one_leg():
    with pytest.raises(ValueError, match="gamma_neutral"):
        Strategy("SPY", SCHED, (Leg("P", delta=-0.25, qty="gamma_neutral"), Leg("C", delta=0.25, qty="gamma_neutral")),
                 FromSchedule(), Contracts(1))
    with pytest.raises(ValueError, match="gamma_neutral"):
        Strategy("SPY", SCHED, (Leg("P", delta=-0.25, qty="gamma_neutral"),), FromSchedule(), Contracts(1))
