import numpy as np
import pandas as pd
import pytest

from optbt.engine.bars import BarCosts, BarExecution, consolidate


def _bars():
    rows = []
    for d, closes in [("2013-06-03", [1.0, 1.2, 1.1]), ("2013-06-04", [2.0, 2.4]), ("2013-06-06", [3.0])]:
        for pub, c in enumerate(closes):
            rows.append(dict(ts_event=pd.Timestamp(d, tz="UTC"), symbol="SPY   130720P00160000", publisher_id=pub,
                             close=c, volume=10))
    return pd.DataFrame(rows)


def test_consolidate_is_venue_median_and_sums_volume():
    c = consolidate(_bars())
    assert list(c["ref"]) == [1.1, 2.2, 3.0]
    assert list(c["volume"]) == [30, 20, 10]
    assert list(c["venues"]) == [3, 2, 1]
    assert c["strike"].iloc[0] == 160.0 and c["type"].iloc[0] == "P"
    assert (c["price_basis"] == "venue_median_close").all()


def test_fill_is_strictly_after_decision_day():
    ex = BarExecution(consolidate(_bars()), BarCosts(per_contract=0.0, slip_frac=0.0, min_slip=0.0))
    key = (pd.Timestamp("2013-07-20"), "P", 160.0)
    f = ex.fill(key, "2013-06-03", 1)
    assert f.fill_day == pd.Timestamp("2013-06-04") and f.price == pytest.approx(2.2)
    assert ex.fill(key, "2013-06-06", 1) is None                      # no later bar: no fill, never the same day


def test_costs_are_adverse_by_side():
    ex = BarExecution(consolidate(_bars()), BarCosts(per_contract=0.65, slip_frac=0.05, min_slip=0.01))
    key = (pd.Timestamp("2013-07-20"), "P", 160.0)
    assert ex.fill(key, "2013-06-03", 2).price == pytest.approx(2.2 * 1.05)
    s = ex.fill(key, "2013-06-03", -2)
    assert s.price == pytest.approx(2.2 * 0.95) and s.fee == pytest.approx(1.30)


def test_no_lookahead_future_bars_do_not_change_past_fills():
    b = _bars()
    ex1 = BarExecution(consolidate(b))
    b2 = b.copy()
    b2.loc[b2.ts_event == pd.Timestamp("2013-06-06", tz="UTC"), "close"] = 99.0
    ex2 = BarExecution(consolidate(b2))
    key = (pd.Timestamp("2013-07-20"), "P", 160.0)
    assert ex1.fill(key, "2013-06-03", 1) == ex2.fill(key, "2013-06-03", 1)
    assert ex1.mark(key, "2013-06-05") == ex2.mark(key, "2013-06-05")
    assert np.isnan(ex1.mark(key, "2013-06-02"))
