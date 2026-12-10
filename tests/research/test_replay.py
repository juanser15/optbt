import numpy as np
import pandas as pd
import pytest

from optbt.engine.loop import run
from optbt.metrics.standard import benchmark
from optbt.research.studies.hmm_options import replay
from optbt.spec.strategy import Costs, Delta, FromSchedule, Leg, RollDates, Strategy

FREE = Costs(stock_per_share=0.0, stock_half_spread=False)


@pytest.fixture(scope="module")
def run_div(daily_store, legacy_market):  # one roll, SPY ex-dividend 2015-03-20 inside
    s = Strategy("SPY", RollDates(("2015-03-02",), ("2015-04-17",)), (Leg("C", delta=0.35),), FromSchedule(), Delta(1.0))
    return run(s, daily_store, legacy_market, end="2015-04-10")


@pytest.fixture(scope="module")
def run_nodiv(daily_store, legacy_market):  # three rolls between ex-dates (2015-03-20, 2015-06-19)
    s = Strategy("SPY", RollDates(("2015-03-23", "2015-04-20", "2015-05-18"), ("2015-05-15", "2015-06-19", "2015-06-19")),
                 (Leg("C", delta=0.35),), FromSchedule(), Delta(1.0))
    return run(s, daily_store, legacy_market, end="2015-06-17")


def _zero(res):
    return pd.Series(0.0, index=res.daily.index.normalize().unique())


def _spot(res, market):
    return market.spot_series.reindex(res.daily.index).to_numpy()


def test_cash_only_earns_tbills(run_nodiv, legacy_market):
    _, cash = benchmark(legacy_market, run_nodiv.daily.index.normalize().unique())
    acct, rolls = replay(run_nodiv, cash, legacy_market, choice=["cash"] * 3)
    assert acct.iloc[-1] == pytest.approx(100_000.0 * float((1 + cash.reindex(acct.index)).prod()), rel=1e-12)
    assert (rolls.units == 0).all() and (rolls.shares == 0).all()


def test_long_stock_tracks_spot_between_dividends(run_nodiv, legacy_market):
    acct, rolls = replay(run_nodiv, _zero(run_nodiv), legacy_market, choice=["stock"] * 3, costs=FREE)
    S = _spot(run_nodiv, legacy_market)
    assert acct.iloc[-1] == pytest.approx(100_000.0 * S[-1] / S[0], rel=1e-12)
    assert rolls.shares.iloc[0] == pytest.approx(100_000.0 / S[0], rel=1e-12)


def test_short_stock_is_resized_at_each_roll(run_nodiv, legacy_market):
    acct, rolls = replay(run_nodiv, _zero(run_nodiv), legacy_market, choice=["stock"] * 3, side=[-1] * 3, costs=FREE)
    sp = legacy_market.spot_series
    edges = list(rolls.index) + [run_nodiv.daily.index[-1]]
    a = 100_000.0
    for t0, t1 in zip(edges[:-1], edges[1:]):
        a *= 2.0 - sp[t1] / sp[t0]
    assert acct.iloc[-1] == pytest.approx(a, rel=1e-12)


def test_long_stock_collects_the_dividend(run_div, legacy_market):
    acct, _ = replay(run_div, _zero(run_div), legacy_market, choice=["stock"], costs=FREE)
    S = _spot(run_div, legacy_market)
    D = float(legacy_market.dividends.loc["2015-03-20"])
    assert D > 0 and acct.iloc[-1] == pytest.approx(100_000.0 * (S[-1] + D) / S[0], rel=1e-12)


def test_stock_costs_are_half_spread_plus_fee_on_shares_traded(run_nodiv, legacy_market):
    c = Costs(stock_per_share=0.0035, stock_half_spread=True)
    acct, rolls = replay(run_nodiv, _zero(run_nodiv), legacy_market, choice=["stock", "stock", "cash"], costs=c)
    sp = legacy_market.spot_spread_series.reindex(rolls.index).to_numpy() / 2 + 0.0035
    traded = np.abs(np.diff(np.r_[0.0, rolls.shares.to_numpy()]))
    after = acct.reindex(rolls.index.normalize()).to_numpy()  # account at the close of each roll day
    assert after == pytest.approx(rolls.equity.to_numpy() - traded * sp, rel=1e-12)
    assert traded[1] < 0.1 * traded[0]  # stock to stock only trades the resize

def test_options_interest_is_on_free_cash_only(run_nodiv, legacy_market):
    r = 0.0002
    cash = pd.Series(r, index=run_nodiv.daily.index.normalize().unique())
    a0, rolls = replay(run_nodiv, _zero(run_nodiv))
    a1, _ = replay(run_nodiv, cash)
    units = rolls.units.reindex(run_nodiv.daily.index).ffill().fillna(0.0).to_numpy()
    V = units * run_nodiv.daily.opt_value.to_numpy()
    A = a0.to_numpy()
    free = np.r_[100_000.0, A[:-1] - V[:-1]]
    gained = a1.iloc[-1] - a0.iloc[-1]
    assert gained == pytest.approx(r * free.sum(), rel=2e-2)
    assert gained < r * np.r_[100_000.0, A[:-1]].sum() - 0.5 * r * V[:-1].sum()
