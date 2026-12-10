import numpy as np
import pandas as pd

from optbt.engine.loop import run
from optbt.spec.strategy import Contracts, FromSchedule, Leg, RollDates, Strategy

SCHED = RollDates(("2015-03-02", "2015-04-01", "2015-05-01"), ("2015-04-17", "2015-05-15", "2015-06-19"))
LEGS = (Leg("P", delta=-0.35), Leg("C", delta=0.25, qty=-1))


def _independent_value(res, store, ts):
    """Option book value at mid after the trades of snapshot ts, rebuilt from the ledger and the store."""
    L = res.ledger[res.ledger.ts <= ts]
    pos = L.groupby(["expiry", "type", "strike"]).qty.sum()
    v = 0.0
    for (e, t, k), q in pos.items():
        if abs(q) < 1e-12:
            continue
        cs = store.series(e, t, k)
        v += q * 100.0 * cs.mid[cs.at(store.ts_index(ts))]
    return v


def test_opt_value_is_the_book_at_mid_after_trading(daily_store, legacy_market):
    s = Strategy("SPY", SCHED, LEGS, FromSchedule(), Contracts(2))
    res = run(s, daily_store, legacy_market, end="2015-06-10", engine="loop")
    v = res.daily.opt_value
    for ts in [pd.Timestamp("2015-03-02 15:30"), pd.Timestamp("2015-03-20 15:30"), pd.Timestamp("2015-04-01 15:30"),
               pd.Timestamp("2015-05-20 15:30")]:
        assert v[ts] == _independent_value(res, daily_store, ts)
    assert v.iloc[-1] == 0.0  # closed at the end
    trade_days = set(res.ledger.ts)
    quiet = [t for t in v.index[1:] if t not in trade_days]
    dv = v.diff().reindex(quiet)
    assert np.allclose(dv.to_numpy(), res.daily.opt_pnl.reindex(quiet).to_numpy(), atol=1e-9)


def test_opt_value_matches_between_engines(daily_store, legacy_market):
    s = Strategy("SPY", SCHED, LEGS, FromSchedule(), Contracts(2))
    a = run(s, daily_store, legacy_market, end="2015-06-10", engine="loop")
    b = run(s, daily_store, legacy_market, end="2015-06-10", engine="fast")
    pd.testing.assert_series_equal(a.daily.opt_value, b.daily.opt_value)
