import pandas as pd
import pytest

from optbt.data.store import ChainStore
from optbt.engine.loop import run
from optbt.data.market import MarketData

STORE = "store_db_bars"
pytestmark = pytest.mark.skipif(not __import__("os").path.exists(STORE), reason="Mode A store not built locally")


def test_bar_store_reports_its_mode_and_never_falls_back_to_same_bar_delta():
    st = ChainStore(STORE, clock="daily")
    assert st.execution_mode == "A_daily_trade_bar"
    ts = st.calendar[5]
    exp = st.nearest_monthly(ts, 28)
    assert st.pick_own_delta(ts, exp, "P", -0.25, 155.0, 0.01, 0.02) is None   # would read bar n: refused


def test_delta_pick_reports_the_delta_actually_hit():
    st = ChainStore(STORE, clock="daily")
    ts = st.calendar[5]
    exp = st.nearest_monthly(ts, 28)
    k, got = st.pick(ts, exp, "P", -0.05, with_delta=True)
    assert k is not None and got < 0 and abs(got - (-0.05)) < 0.05
