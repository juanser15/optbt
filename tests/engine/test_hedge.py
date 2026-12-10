from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from optbt.data.market import MarketData
from optbt.data.store import ChainStore
from optbt.engine.hedge import hedge_step, run_hedge
from optbt.engine.loop import run
from optbt.spec.strategy import Contracts, Costs, FromSchedule, Hedge, Leg, RollDates, Strategy

LEGACY4 = Path(__file__).resolve().parents[2] / "store_legacy4"
V1 = (Leg("P", delta=-0.35, qty=-1), Leg("C", delta=0.35, qty=-1), Leg("P", delta=-0.10), Leg("C", delta=0.10))


def test_hedge_step_accounting():
    h, pnl, cost = hedge_step(-50.0, -80.0, True, 100.0, 101.0, 0.5, 0.05, 1 / 365, 0.02, Costs())
    assert h == -80.0
    # short 50 shares: loses 50 on the +1 move, PAYS the 0.5 dividend, earns financing on the short proceeds
    assert pnl == pytest.approx(-50.0 * 1.0 - 50.0 * 0.5 + 50.0 * 100.0 * 0.05 / 365, abs=1e-12)
    h3, pnl3, _ = hedge_step(50.0, 50.0, False, 100.0, 99.5, 0.5, 0.0, 0.0, 0.02, Costs())
    assert pnl3 == pytest.approx(0.0, abs=1e-12)  # long stock over the ex-date: price drop offset by the dividend
    assert cost == pytest.approx(30.0 * (0.01 + 0.0035), abs=1e-12)
    h2, _, c2 = hedge_step(-50.0, -80.0, False, 100.0, 101.0, 0.0, 0.05, 1 / 365, 0.02, Costs())
    assert h2 == -50.0 and c2 == 0.0


@pytest.fixture(scope="module")
def legacy4(spyth_root, tmp_path_factory):
    if not (LEGACY4 / "underlying=SPY").exists():
        pytest.skip("store_legacy4 not built; run tools/ingest.py store legacy4")
    st = ChainStore(str(LEGACY4), clock="all", cache_dir=str(tmp_path_factory.mktemp("c4")))
    sn = pd.read_parquet(spyth_root / "snapshots.parquet")
    sn.index = pd.to_datetime(sn.index)
    mk = MarketData(str(LEGACY4), clock="all", spot_override=sn[sn.spot_source == "parity"].S,
                    override_source="parity_legacy")
    return st, mk


@pytest.mark.parametrize("mode", ["none", "daily", "hourly"])
def test_hedge_mechanics_match_v1_exactly(mode, legacy4, golden, spyth_root):
    """Feed the v1 study's own book delta and spot into run_hedge: stock P&L, costs and rebalance counts agree to
    1e-9 per snapshot. This isolates the hedge code from the v1 input's quote quirks (see the end-to-end test)."""
    import pickle
    st, mk = legacy4
    o, nreb = pickle.load(open(spyth_root / "sim_results.pkl", "rb"))[("1x1", mode)]
    sn = pd.read_parquet(spyth_root / "snapshots.parquet")
    sn.index = pd.to_datetime(sn.index)
    g = o.index
    divs = np.zeros(len(g))
    for d, a in mk.dividends.items():
        k = np.searchsorted(g.normalize().values, np.datetime64(d))
        if k < len(g):
            divs[k] += a
    reb = {"none": np.zeros(len(g), bool), "hourly": np.ones(len(g), bool),
           "daily": sn.is_daily.reindex(g).to_numpy(bool)}[mode]
    rates = np.array([mk.rate(d) for d in g.normalize()])
    if mode == "none":
        assert nreb == 0 and (o.stk_pnl == 0).all()
        return
    h, pnl, cost, n = run_hedge(o.opt_delta.to_numpy(float), o.S.to_numpy(float), sn.uspr.reindex(g).to_numpy(float),
                                g.values, rates, divs, reb, Costs(), 0, len(g) - 1)
    assert n == nreb == golden[f"v1_1x1_{mode}_rebalances"]
    hp = np.r_[0.0, h[:-1]]
    legacy = pnl - 2.0 * hp * divs  # the study charged -h*div (reversed dividend sign)
    assert np.allclose(legacy, o.stk_pnl, atol=1e-9, rtol=0) and np.allclose(cost, o.stk_cost, atol=1e-9, rtol=0)
    assert (np.abs(hp * divs) > 0).sum() >= 40  # the correction is real: dividends hit a held hedge every quarter
    assert np.allclose(h, o.hedge_sh, atol=1e-9, rtol=0)


# v1 input quirks the engine does not reproduce: the study kept 0/0 (no-quote) rows as zero marks and cleaned each
# leg on its holding window; the engine treats no-quote rows as missing and cleans each contract on its own history.
# On the knowingly contaminated v1 extract this moves a few snapshots (e.g. 2014-03-10 13:30, 2020-03-09 10:30).
V1_INPUT_TOL = {"none": 1e-12, "daily": 1.5e-3, "hourly": 1.5e-3}


@pytest.mark.parametrize("mode,hedge", [("none", "none"), ("daily", "daily"), ("hourly", "intraday")])
def test_golden_v1_1x1(mode, hedge, legacy4, golden, rolls, legacy_div_adjust):
    st, mk = legacy4
    res = run(Strategy("SPY", rolls, V1, FromSchedule(), Contracts(1), hedge=Hedge(mode=hedge)), st, mk)
    adj = legacy_div_adjust(res, mk) if mode != "none" else 0.0
    assert abs(res.daily.ret.sum() - adj - golden[f"v1_1x1_{mode}_sum_ret"]) < V1_INPUT_TOL[mode]
    # the study used vendor delta 0 on rows with missing greeks; the engine carries the last valid delta
    assert abs(res.qa["rebalances"] - golden[f"v1_1x1_{mode}_rebalances"]) <= 5
    assert res.qa["spot_missing_ts"] == 1  # 2021-05-05 11:30 has no underlying quote: skipped by the hedge


def test_intraday_needs_all_clock(daily_store, legacy_market, rolls):
    with pytest.raises(ValueError, match="intraday"):
        run(Strategy("SPY", rolls, V1, FromSchedule(), Contracts(1), hedge=Hedge(mode="intraday")), daily_store,
            legacy_market)


def test_daily_hedge_neutralises_delta(daily_store, legacy_market, rolls):
    res = run(Strategy("SPY", rolls, V1[2:], FromSchedule(), Contracts(1), hedge=Hedge(mode="daily")), daily_store,
              legacy_market, end="2014-12-31")
    h = res.extra["hedge_shares"]
    bd = res.extra["book_delta_shares"]
    assert np.allclose(h + bd, 0.0, atol=1e-9)
    assert (res.daily.stk_cost >= 0).all() and res.daily.stk_cost.sum() > 0


def test_intraday_hedge_on_clean_store_window(store_root):
    """The clean 'all' store (73M rows) is loaded by year window and DTE cap; intraday hedging runs on clean data."""
    from optbt.engine.checks import check_run
    st = ChainStore(str(store_root), clock="all", years=(2012,), max_dte=135)
    assert st.calendar.min().year == 2012 and st.calendar.max().year == 2012
    assert st.data_version != ChainStore.__name__ and len(st.data_version) == 12
    mk = MarketData(str(store_root), clock="all")
    sched = RollDates(("2012-04-02", "2012-05-01", "2012-06-01"), ("2012-06-16", "2012-07-21", "2012-08-18"))
    res = run(Strategy("SPY", sched, (Leg("P", delta=-0.10),), FromSchedule(), Contracts(1),
                       hedge=Hedge(mode="intraday")), st, mk, engine="loop")
    assert check_run(res) == [] and res.qa["rebalances"] > 50 and res.qa["skipped_rolls"] == 0
