import time

import numpy as np
import pandas as pd
import pytest

from optbt.engine.loop import run
from optbt.research.sweep import replace_path, sweep
from optbt.spec.rules import DeltaTrigger, NoResetBelowDTE
from optbt.spec.strategy import Contracts, FromSchedule, Hedge, Leg, Strategy

V1 = (Leg("P", delta=-0.35, qty=-1), Leg("C", delta=0.35, qty=-1), Leg("P", delta=-0.10, qty=1), Leg("C", delta=0.10, qty=1))


def test_replace_path():
    from optbt.spec.strategy import Monthly, NearestMonthly
    s = Strategy("SPY", Monthly(), V1, NearestMonthly(35), Contracts(1))
    t = replace_path(s, "legs.2.qty", 3)
    assert t.legs[2].qty == 3 and s.legs[2].qty == 1 and t.legs[0] == s.legs[0]
    assert replace_path(s, "hedge.mode", "daily").hedge.mode == "daily"


def test_grid_equals_individual_runs(daily_store, legacy_market, rolls):
    base = Strategy("SPY", rolls, V1, FromSchedule(), Contracts(1))
    out = sweep(base, {"legs.2.qty": [1, 3], "hedge.mode": ["none", "daily"]}, daily_store, legacy_market)
    assert len(out) == 4 and {"cagr", "sharpe", "vol", "max_dd", "n_option_trades", "config_hash"} <= set(out.columns)
    for r in out.itertuples():
        s = replace_path(replace_path(base, "legs.2.qty", getattr(r, "legs_2_qty")), "hedge.mode", getattr(r, "hedge_mode"))
        assert r.config_hash == s.config_hash()
        assert r.sum_ret == pytest.approx(run(s, daily_store, legacy_market).daily.ret.sum(), abs=1e-12)


def test_parallel_equals_serial_and_path_dependent(daily_store, legacy_market, rolls):
    base = Strategy("SPY", rolls, (Leg("P", delta=-0.10),), FromSchedule(), Contracts(1),
                    rules=(DeltaTrigger(max_target_abs=None), NoResetBelowDTE(10)))
    g = {"rules.0.add": [0.15, 0.25, 0.35]}
    a = sweep(base, g, daily_store, legacy_market, n_jobs=1)
    b = sweep(base, g, daily_store, legacy_market, n_jobs=2)
    assert np.allclose(a.sum_ret, b.sum_ret, atol=1e-15) and list(a.rules_0_add) == [0.15, 0.25, 0.35]


def test_thousand_static_runs_fast(daily_store, legacy_market, rolls):
    base = Strategy("SPY", rolls, V1, FromSchedule(), Contracts(1))
    grid = {"legs.0.qty": list(np.arange(-1.0, -11.0, -1.0)), "legs.2.qty": list(np.arange(1.0, 11.0)),
            "legs.3.qty": list(np.arange(0.0, 10.0))}
    t = time.perf_counter()
    out = sweep(base, grid, daily_store, legacy_market, n_jobs=2)
    dt = time.perf_counter() - t
    print(f"\n1000 static runs in {dt:.1f} s")
    assert len(out) == 1000 and out.sum_ret.notna().all() and dt < 60
    assert len(daily_store._unit_cache) >= 1


def test_random_sample(daily_store, legacy_market, rolls):
    base = Strategy("SPY", rolls, V1, FromSchedule(), Contracts(1))
    out = sweep(base, {"legs.2.qty": [1, 2, 3, 4], "legs.3.qty": [0, 1, 2, 3]}, daily_store, legacy_market, sample=5, seed=1)
    assert len(out) == 5 and len(out.drop_duplicates(["legs_2_qty", "legs_3_qty"])) == 5


def test_replace_path_rejects_negative_index(rolls):
    base = Strategy("SPY", rolls, V1, FromSchedule(), Contracts(1))
    with pytest.raises(ValueError, match="index"):
        replace_path(base, "legs.-1.qty", 2.0)
    with pytest.raises(IndexError):
        replace_path(base, "legs.9.qty", 2.0)


def test_static_sweep_builds_unit_aggregates_once(daily_store, legacy_market, rolls, monkeypatch):
    import optbt.engine.fastpath as fp
    base = Strategy("SPY", rolls, V1, FromSchedule(), Contracts(1))
    daily_store.__dict__.get("_unit_cache", {}).pop(fp._key(base, legacy_market, None, None, True), None)
    calls, orig = [], fp._Static.build
    monkeypatch.setattr(fp._Static, "build", lambda self: calls.append(1) or orig(self))
    out = sweep(base, {"legs.0.qty": [-1.0, -2.0, -3.0], "legs.3.qty": [0.0, 1.0, 2.0]}, daily_store, legacy_market)
    assert len(out) == 9 and len(calls) == 1
    assert sum(k[0] == base.selector_key for k in daily_store._unit_cache) == 1
