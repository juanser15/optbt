import numpy as np
import pandas as pd
import pytest

from optbt.engine.checks import check_run
from optbt.engine.loop import run
from optbt.spec.rules import DeltaTrigger, GainTrigger, MinResetGap, NoResetBelowDTE
from optbt.spec.strategy import Budget, Contracts, FromSchedule, Hedge, Leg, Strategy

LEGS = {"P10": (Leg("P", delta=-0.10),), "STR10": (Leg("P", delta=-0.10), Leg("C", delta=0.10)),
        "BX13": (Leg("P", delta=-0.35, qty=-1), Leg("P", delta=-0.10, qty=3)),
        "ZCV1": (Leg("P", delta=-0.35, qty=-1), Leg("C", delta=0.35, qty=-1), Leg("P", delta=-0.10, qty="zero_premium"),
                 Leg("C", delta=0.10, qty="zero_premium"))}
RULES = {"hold": (), "delta": (DeltaTrigger(max_target_abs=None), NoResetBelowDTE(10)),
         "gain": (GainTrigger(4.0), NoResetBelowDTE(10))}


@pytest.mark.parametrize("name", list(LEGS))
@pytest.mark.parametrize("trig", list(RULES))
def test_invariants_all_goldens(name, trig, daily_store, legacy_market, rolls):
    res = run(Strategy("SPY", rolls, LEGS[name], FromSchedule(), Contracts(1), rules=RULES[trig]), daily_store, legacy_market)
    assert check_run(res) == []


def test_invariants_hedged_and_budget(daily_store, legacy_market, rolls):
    s = Strategy("SPY", rolls, LEGS["STR10"], FromSchedule(), Budget(lambda ts, row, n: 0.001 * n),
                 rules=(DeltaTrigger(), MinResetGap(7), NoResetBelowDTE(10)), hedge=Hedge(mode="daily"))
    assert check_run(run(s, daily_store, legacy_market)) == []


def test_check_run_catches_violations(daily_store, legacy_market, rolls):
    res = run(Strategy("SPY", rolls, LEGS["P10"], FromSchedule(), Contracts(1)), daily_store, legacy_market)
    res.daily.iloc[5, res.daily.columns.get_loc("opt_cost")] = -1.0
    res.ledger.loc[res.ledger.index[0], "price"] = np.nan
    out = check_run(res)
    assert any("negative" in v for v in out) and any("NaN price" in v for v in out) and any("identity" in v for v in out)


def test_data_qa_parity(daily_store, legacy_market, rolls):
    res = run(Strategy("SPY", rolls, LEGS["P10"], FromSchedule(), Contracts(1)), daily_store, legacy_market)
    assert res.qa["parity_resid_n"] == 20
    assert res.qa["parity_resid_median"] < 0.10
