import time

import numpy as np
import pytest

from optbt.engine.loop import run
from optbt.spec.rules import DeltaTrigger, NoResetBelowDTE
from optbt.spec.strategy import Contracts, FromSchedule, Leg, Strategy


def _best_time(fn, n=9):
    """Best of n after a warm-up: the least noisy timing on a shared 2-core box (median flaked at 6.7-11.7 ms)."""
    fn()  # warm-up: series cache, unit aggregates, numba compile
    ts = []
    for _ in range(n):
        t = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t)
    return float(np.min(ts))


def test_speed(daily_store, legacy_market, rolls):
    p10 = (Leg("P", delta=-0.10),)
    trig = Strategy("SPY", rolls, p10, FromSchedule(), Contracts(1),
                    rules=(DeltaTrigger(max_target_abs=None), NoResetBelowDTE(10)))
    static = Strategy("SPY", rolls, p10, FromSchedule(), Contracts(1))
    t_trig = _best_time(lambda: run(trig, daily_store, legacy_market))
    t_static = _best_time(lambda: run(static, daily_store, legacy_market))
    print(f"\nP10 delta-trigger {t_trig * 1e3:.1f} ms, static P10 {t_static * 1e3:.2f} ms")
    assert t_trig < 0.1
    assert t_static < 0.01
