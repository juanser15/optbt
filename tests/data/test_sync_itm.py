"""In-the-money prices come from the liquid out-of-the-money option at the same strike (put-call parity at the close)."""
import numpy as np
import pandas as pd
import pytest

from optbt.data.sync import sync_itm

D, E = pd.Timestamp("2020-03-13"), pd.Timestamp("2020-03-20")


def cb(rows):
    c = ["day", "root", "expiry", "type", "strike", "ref", "lo", "hi", "volume", "venues"]
    return pd.DataFrame([(D, "SPY", E, t, k, p, p, p, 10, 3) for t, k, p in rows], columns=c)


def go(rows, spot=269.32, r=0.0, divs=None, european=False):
    s = pd.Series([spot], index=[D])
    out = sync_itm(cb(rows), s, lambda d: r, divs if divs is not None else pd.Series(dtype=float), european)
    return out.set_index(["type", "strike"])


def test_stale_deep_itm_put_is_repriced_from_the_call():
    o = go([("P", 337.0, 79.28), ("C", 337.0, 0.01)])
    assert o.loc[("P", 337.0), "ref"] == pytest.approx(0.01 + 337.0 - 269.32)
    assert o.loc[("P", 337.0), "price_src"] == "parity"
    assert o.loc[("C", 337.0), "ref"] == 0.01 and o.loc[("C", 337.0), "price_src"] == "trade"


def test_itm_contract_without_a_trade_is_added_when_its_partner_traded():
    o = go([("C", 337.0, 0.01)])
    assert o.loc[("P", 337.0), "ref"] == pytest.approx(67.69)
    assert o.loc[("P", 337.0), "volume"] == 0


def test_american_floor_and_european_no_floor():
    a = go([("P", 337.0, 60.0), ("C", 337.0, 0.01)], r=0.10)
    e = go([("P", 337.0, 60.0), ("C", 337.0, 0.01)], r=0.10, european=True)
    T = 7 / 365
    assert a.loc[("P", 337.0), "ref"] == pytest.approx(337.0 - 269.32)
    assert e.loc[("P", 337.0), "ref"] == pytest.approx(0.01 + 337.0 * np.exp(-0.10 * T) - 269.32)


def test_dividend_before_expiry_enters_parity():
    dv = pd.Series([1.40], index=[pd.Timestamp("2020-03-20")])
    o = go([("C", 280.0, 2.0)], divs=dv)
    assert o.loc[("P", 280.0), "ref"] == pytest.approx(2.0 + 280.0 - 269.32 + 1.40)
    past = pd.Series([1.40], index=[D])  # ex-date is today: already out of the spot
    assert go([("C", 280.0, 2.0)], divs=past).loc[("P", 280.0), "ref"] == pytest.approx(12.68)


def test_itm_without_partner_is_floored_at_intrinsic_and_flagged():
    o = go([("P", 337.0, 60.0)])
    assert o.loc[("P", 337.0), "ref"] == pytest.approx(67.68)
    assert o.loc[("P", 337.0), "price_src"] == "intrinsic_floor"
