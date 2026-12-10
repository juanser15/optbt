import numpy as np
import pandas as pd
import pytest

from optbt.engine.checks import perturb_after, perturb_market_after
from optbt.research.walkforward import walk_forward
from optbt.spec.strategy import Contracts, FromSchedule, Leg, RollDates, Strategy


@pytest.fixture(scope="module")
def cands(rolls):
    mk = lambda d: Strategy("SPY", rolls, (Leg("P", delta=d),), FromSchedule(), Contracts(1))  # noqa: E731
    return {"P05": mk(-0.05), "P10": mk(-0.10), "P25": mk(-0.25)}


def test_windows_and_oos(cands, daily_store, legacy_market):
    wf = walk_forward(cands, daily_store, legacy_market, fit_years=3, test_years=1)
    ch = wf.choices
    assert list(ch.test_start.dt.year) == list(range(2015, 2024))
    assert set(ch.chosen) <= set(cands)
    o = wf.oos
    assert o.index.is_monotonic_increasing and not o.index.duplicated().any()
    assert o.index.min() >= ch.test_start.min() and o.index.max() <= daily_store.calendar.max()


def test_choice_ignores_data_after_test_start(cands, daily_store, legacy_market):
    wf = walk_forward(cands, daily_store, legacy_market)
    k = 4
    t0 = wf.choices.test_start.iloc[k]
    st2 = perturb_after(daily_store, t0 - pd.Timedelta(1, "D"), seed=5)
    mk2 = perturb_market_after(legacy_market, t0 - pd.Timedelta(1, "D"), seed=5)
    wf2 = walk_forward(cands, st2, mk2)
    pd.testing.assert_frame_equal(wf.choices.iloc[:k + 1], wf2.choices.iloc[:k + 1])


def test_candidate_without_fit_data_is_excluded(cands, daily_store, legacy_market, rolls):
    late = RollDates(tuple(d for d in rolls.dates if d >= "2019-01-01"), tuple(e for d, e in zip(rolls.dates, rolls.expiries) if d >= "2019-01-01"))
    c = dict(cands, LATE=Strategy("SPY", late, (Leg("P", delta=-0.02),), FromSchedule(), Contracts(1)))
    wf = walk_forward(c, daily_store, legacy_market)
    early = wf.choices[wf.choices.test_start.dt.year < 2020]  # LATE starts 2019: no fit data before 2020
    assert (early.chosen != "LATE").all() and early.fit_LATE.isna().all()


def _gappy(rolls):
    keep = [(d, e) for d, e in zip(rolls.dates, rolls.expiries) if d < "2014-01-01" or d >= "2019-01-01"]
    return RollDates(tuple(d for d, _ in keep), tuple(e for _, e in keep))


def test_flat_days_are_not_scored(cands, daily_store, legacy_market, rolls):
    # GAPPY holds puts in 2013 and from 2019: its flat 2014-2018 must not score ann_ret 0 against bleeding put books
    c = dict(cands, GAPPY=Strategy("SPY", _gappy(rolls), (Leg("P", delta=-0.10),), FromSchedule(), Contracts(1)))
    wf = walk_forward(c, daily_store, legacy_market, metric="ann_ret")
    mid = wf.choices[(wf.choices.test_start.dt.year >= 2017) & (wf.choices.test_start.dt.year <= 2019)]
    assert mid.fit_GAPPY.isna().all() and (mid.chosen != "GAPPY").all()
    assert wf.held.GAPPY.loc["2015"].eq(False).all() and wf.held.GAPPY.loc["2020"].all()
