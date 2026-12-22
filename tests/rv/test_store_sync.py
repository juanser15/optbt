import numpy as np
import pandas as pd
import pytest

from optbt.rv.store import sync_itm_forward

D, E = pd.Timestamp("2020-03-13"), pd.Timestamp("2020-03-20")


def test_itm_row_repriced_from_otm_partner_and_otm_untouched():
    b = pd.DataFrame([(D, E, "P", 337.0, 79.28), (D, E, "C", 337.0, 0.01), (D, E, "P", 340.0, 80.0)],
                     columns=["day", "expiry", "type", "strike", "ref"]).assign(F=269.0, spot=269.3, td=5)
    o = sync_itm_forward(b, 0.0).set_index(["type", "strike"])
    assert o.loc[("P", 337.0), "ref"] == pytest.approx(68.01)
    assert o.loc[("C", 337.0), "ref"] == 0.01
    assert o.loc[("P", 340.0), "ref"] == 80.0 and o.loc[("P", 340.0), "price_src"] == "trade"
    assert len(o) == 3
