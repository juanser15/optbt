import numpy as np
import pandas as pd
import pytest

from optbt.data.market import MarketData


@pytest.fixture(scope="module")
def md(store_root):
    return MarketData(str(store_root), clock="daily")


def test_parity_fill_2023(md):
    ts = pd.Timestamp("2023-02-01 15:30")
    assert md.spot_source(ts) == "parity"
    assert 380 < md.spot(ts) < 440
    assert md.qa["parity_spot_ts"] == 66  # Jan-03 .. Apr-06 2023 daily snapshots without an underlying quote
    assert abs(md.parity_bias) < 0.5


def test_parity_accuracy_on_overlap(md):
    # after the bias correction, parity spot tracks the reported spot on the overlap window
    assert md.qa["parity_overlap_n"] >= 10  # 13 daily snapshots in the 21 days before 2023-01-03
    assert md.qa["parity_overlap_mae"] < 0.15  # 0.069 observed with discrete dividends (0.35-0.62 with a yield)


def test_chain_spot_matches_reported(md, spyth_root):
    sn = pd.read_parquet(spyth_root / "snapshots.parquet")
    sn.index = pd.to_datetime(sn.index)
    ts = pd.Timestamp("2020-03-16 15:30")
    assert md.spot_source(ts) == "chain"
    assert abs(md.spot(ts) - sn.S[ts]) < 0.05
    daily = sn[sn.is_daily & (sn.spot_source == "reported")].S
    common = daily.index.intersection(md.calendar("daily"))
    assert len(common) > 2700
    assert np.abs(md.spot_series.reindex(common) - daily[common]).max() < 1e-9


def test_rates_and_dividends(md):
    assert 0.0 <= md.rate("2019-06-03") < 0.03
    assert md.dividends.index.is_monotonic_increasing and (md.dividends > 0).all()
    assert 0.01 < md.qyield("2019-06-03") < 0.025


def test_spot_override_is_flagged(store_root):
    ts = pd.Timestamp("2023-02-01 15:30")
    md2 = MarketData(str(store_root), clock="daily", spot_override=pd.Series({ts: 410.0}), override_source="external")
    assert md2.spot(ts) == 410.0 and md2.spot_source(ts) == "external"


def test_spot_spread_never_negative(md):
    # the 13:15 half-day snapshots of 2012-11-23 and 2013-11-29 carry crossed underlying quotes
    assert (md.spot_spread_series > 0).all()
    assert md.qa["spot_spread_crossed_ts"] >= 2
    assert md.spot_spread("2012-11-23 13:15") == 0.01


def test_parity_bias_uses_only_earlier_snapshots(md):
    # the bias must not peek at data after the gap it fills
    assert md.qa["parity_overlap_side"] == "before"
    assert md.qa["parity_overlap_last_ts"] < pd.Timestamp("2023-01-03")
