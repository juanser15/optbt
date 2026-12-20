import os
from pathlib import Path

import pytest

STORE = os.environ.get("OPTBT_SPXW_STORE", "/home/claude/stores/SPXW")


@pytest.mark.skipif(not Path(STORE).exists(), reason="needs a SPXW daily-bar store (OPTBT_SPXW_STORE)")
@pytest.mark.parametrize("engine", ["loop", "fast"])
def test_spxw_short_calls_are_never_early_exercised(engine):
    from optbt.data.market import MarketData
    from optbt.data.store import ChainStore
    from optbt.engine.loop import run
    from optbt.spec.strategy import Contracts, Leg, Monthly, NearestMonthly, Strategy
    s = Strategy("SPXW", Monthly(), (Leg("C", delta=0.6, qty=-1),), NearestMonthly(min_dte=28), Contracts(1))
    st = ChainStore(STORE, underlying="SPXW", clock="daily", cache_dir=str(Path(STORE) / "cache"))
    r = run(s, st, MarketData(STORE, clock="daily", underlying="SPXW"), start="2019-01-01", end="2020-12-31", engine=engine)
    assert r.qa.get("early_exercises", 0) == 0
    assert r.qa.get("early_exercise_flags", 0) == 0
