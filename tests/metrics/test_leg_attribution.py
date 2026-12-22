import os
from pathlib import Path

import numpy as np
import pytest

from optbt.metrics.attribution import BUCKETS

STORE = os.environ.get("OPTBT_SPY_STORE", "/home/claude/stores/SPY")


@pytest.mark.skipif(not Path(STORE).exists(), reason="needs a SPY daily store (OPTBT_SPY_STORE)")
@pytest.mark.parametrize("engine,settle", [("loop", "snapshot"), ("fast", "snapshot"), ("loop", "close")])
def test_legs_and_greeks_sum_to_the_engine_pnl(engine, settle):
    from optbt.data.market import MarketData
    from optbt.data.store import ChainStore
    from optbt.engine.loop import run
    from optbt.metrics.legs import leg_attribution
    from optbt.spec.strategy import Contracts, Leg, Monthly, NearestMonthly, Strategy
    st, mk = ChainStore(STORE), MarketData(STORE)
    s = Strategy("SPY", Monthly(), (Leg("P", delta=-0.4, qty=-1), Leg("P", delta=-0.05, qty=3), Leg("C", delta=0.4, qty=-1)),
                 NearestMonthly(min_dte=20), Contracts(1), settle=settle)
    r = run(s, st, mk, "2019-06-01", "2020-06-30", engine=engine)
    a = leg_attribution(r, st, mk)
    tot = a.groupby("ts").actual.sum().reindex(r.daily.index).fillna(0.0)
    np.testing.assert_allclose(tot, r.daily.opt_pnl, atol=1e-6)
    np.testing.assert_allclose(a[list(BUCKETS)].sum(axis=1) + a.residual, a.actual, atol=1e-6)
    assert set(a.leg) == {"short P", "long P", "short C"}
