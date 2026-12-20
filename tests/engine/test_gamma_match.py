import json

import pandas as pd
import pytest

from optbt.engine.loop import run
from optbt.spec.strategy import Contracts, FromSchedule, Leg, RollDates, Strategy

SCHED = RollDates(("2015-03-02",), ("2015-06-19",))  # ~3 months


def test_gamma_match_call_pairs_a_25d_put_with_a_further_otm_call(daily_store, legacy_market):
    legs = (Leg("P", delta=-0.25, qty=1), Leg("C", gamma_match=True, qty=-1))
    res = run(Strategy("SPY", SCHED, legs, FromSchedule(), Contracts(1)), daily_store, legacy_market, end="2015-04-10")
    op = res.ledger[res.ledger.reason == "open"].set_index("type")
    i = daily_store.ts_index(op.ts.iloc[0])
    g = {t: daily_store.series(r.expiry, t, r.strike) for t, r in op.iterrows()}
    gp, gc = (g[t].gamma[g[t].at(i)] for t in ("P", "C"))
    dc = g["C"].delta[g["C"].at(i)]
    spot = legacy_market.spot_series[op.ts.iloc[0]]
    assert op.loc["C", "strike"] > spot and 0.05 < dc < 0.25  # further out than the 25-delta mirror (skew)
    q = daily_store.quotes(op.ts.iloc[0], op.loc["C", "expiry"], "C")
    assert abs(gc - gp) <= 0.25 * gp  # nearest listed strike to the put's gamma
    assert q is not None


def test_gamma_match_validation():
    with pytest.raises(ValueError):
        Leg("C", delta=0.2, gamma_match=True)
    with pytest.raises(ValueError, match="gamma_match"):
        Strategy("SPY", SCHED, (Leg("C", gamma_match=True, qty=-1),), FromSchedule(), Contracts(1))


def test_existing_config_hashes_are_unchanged():
    import pytest
    from pathlib import Path
    if not Path("store/underlying=SPY/clock=daily").exists():
        pytest.skip("needs the local Cboe SPY daily store")
    from optbt.research.registry import REGISTRY, Registry
    t = Registry(REGISTRY).table()
    row = t[(t.name == "small_put_1m_d35-v5") & (t.status == "pending")].iloc[0]
    from optbt.data.store import ChainStore
    from optbt.research.studies.hmm_riskoff import build
    from optbt.research.studies.hmm_surface import inputs_path, load_regimes
    st = ChainStore("store", cache_dir="store/cache")
    s = build(load_regimes(inputs_path(), st.calendar.normalize().unique()), st, "small_put", "1m", 0.35)
    assert s.config_hash() == row.config_hash


def test_gamma_match_books_use_the_loop_engine():
    s = Strategy("SPY", SCHED, (Leg("P", delta=-0.25), Leg("C", gamma_match=True, qty=-1)), FromSchedule(), Contracts(1))
    assert not s.is_static()
