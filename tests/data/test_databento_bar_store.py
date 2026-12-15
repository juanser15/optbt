import numpy as np
import pandas as pd
import pytest

from optbt.data.adapters.databento_bar_store import BandCosts, bar_chain
from optbt.pricing.bs import bs_greeks, implied_vol


def _bars():
    # one contract, three sessions, two venues on the first day
    rows = []
    for d, closes in [("2013-06-03", [2.0, 2.2]), ("2013-06-04", [3.0]), ("2013-06-05", [4.0])]:
        for pub, c in enumerate(closes):
            rows.append(dict(ts_event=pd.Timestamp(d, tz="UTC"), symbol="SPY   130720P00160000", publisher_id=pub,
                             close=c, volume=5))
    return pd.DataFrame(rows)


SPOT = pd.Series([160.0, 158.0, 155.0], index=pd.to_datetime(["2013-06-03", "2013-06-04", "2013-06-05"]))


def _chain(**kw):
    return bar_chain(_bars(), spot_close=SPOT, rate=lambda d: 0.01, qyield=lambda d: 0.02, costs=BandCosts(**kw))


def test_prices_are_todays_bar_and_greeks_are_yesterdays():
    ch = _chain(half_frac=0.05, min_half=0.01)
    assert list(ch.ts) == [pd.Timestamp("2013-06-04 16:00"), pd.Timestamp("2013-06-05 16:00")]  # first day: no greeks
    r = ch.iloc[0]
    assert (r.bid + r.ask) / 2 == pytest.approx(3.0)
    assert r.ask - r.bid == pytest.approx(2 * 0.15)
    assert r.greeks_asof == pd.Timestamp("2013-06-03")
    T = (pd.Timestamp("2013-07-20 16:00") - pd.Timestamp("2013-06-03 16:00")).total_seconds() / (365 * 86400)
    iv = implied_vol(np.array([2.1]), 160.0, np.array([160.0]), T, 0.01, 0.02, np.array(["P"]))[0]
    assert r.iv == pytest.approx(iv, rel=1e-9)
    assert r.delta == pytest.approx(bs_greeks(160.0, 160.0, T, iv, 0.01, 0.02, "P")["delta"], rel=1e-9)
    assert r.spot_bid == r.spot_ask == 158.0                      # spot of the execution/valuation session
    assert r.price_basis == "bar_venue_median_close_band" and r.execution_mode == "A_daily_trade_bar"


def test_min_half_band_floor_and_never_crossed():
    ch = _chain(half_frac=0.0, min_half=0.01)
    assert (ch.ask - ch.bid).round(6).eq(0.02).all() and (ch.bid <= ch.ask).all()


def test_no_lookahead_changing_tomorrows_bar_keeps_todays_greeks():
    b = _bars()
    b2 = b.copy()
    b2.loc[b2.ts_event == pd.Timestamp("2013-06-05", tz="UTC"), "close"] = 50.0
    c1 = bar_chain(b, SPOT, lambda d: 0.01, lambda d: 0.02, BandCosts())
    c2 = bar_chain(b2, SPOT, lambda d: 0.01, lambda d: 0.02, BandCosts())
    for col in ("iv", "delta", "gamma", "vega", "theta", "bid", "ask"):
        assert c1[col].iloc[0] == c2[col].iloc[0]
    assert c1.delta.iloc[1] == c2.delta.iloc[1]                   # 06-05 greeks come from 06-04, unchanged
