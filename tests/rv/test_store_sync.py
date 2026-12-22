import numpy as np
import pandas as pd
import pytest

from optbt.rv.store import is_relisting, sync_itm_forward

D, E = pd.Timestamp("2020-03-13"), pd.Timestamp("2020-03-20")


def test_itm_row_repriced_from_otm_partner_and_otm_untouched():
    b = pd.DataFrame([(D, E, "P", 337.0, 79.28), (D, E, "C", 337.0, 0.01), (D, E, "P", 340.0, 80.0)],
                     columns=["day", "expiry", "type", "strike", "ref"]).assign(F=269.0, spot=269.3, td=5, volume=10)
    o = sync_itm_forward(b, 0.0).set_index(["type", "strike"])
    assert o.loc[("P", 337.0), "ref"] == pytest.approx(68.01)
    assert o.loc[("C", 337.0), "ref"] == 0.01
    assert o.loc[("P", 340.0), "ref"] == 80.0 and o.loc[("P", 340.0), "price_src"] == "trade_itm"
    assert len(o) == 3


def test_itm_row_is_added_when_only_its_partner_traded():
    b = pd.DataFrame([(D, E, "C", 337.0, 0.01)], columns=["day", "expiry", "type", "strike", "ref"]).assign(
        F=269.0, spot=269.3, td=5, volume=10)
    o = sync_itm_forward(b, 0.0).set_index(["type", "strike"])
    assert o.loc[("P", 337.0), "ref"] == pytest.approx(68.01) and o.loc[("P", 337.0), "volume"] == 0


def test_crash_keeps_its_contracts_and_a_split_does_not():
    prev = {(E, t, float(k)) for t in "CP" for k in range(300, 400, 5)}
    crash = {x for x in prev if x[2] < 390} | {(E, "P", 200.0)}
    split = {(E, t, k / 4) for _, t, k in prev}
    assert not is_relisting(prev, crash) and is_relisting(prev, split)
