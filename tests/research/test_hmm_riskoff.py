import pandas as pd
import pytest

from optbt.research.studies.hmm_riskoff import STRUCTURES, build, legs_for, plan
from optbt.spec.strategy import Contracts, Delta


def test_structures_are_the_four_preregistered_ones():
    assert set(STRUCTURES) == {"collar", "gn_collar", "backspread", "small_put"}


def test_legs_for_each_structure():
    c = legs_for("collar", 0.25)
    assert [(l.type, l.delta, l.qty) for l in c] == [("P", -0.25, 1), ("C", 0.25, -1)]
    g = legs_for("gn_collar", 0.35)
    assert [(l.type, l.delta, l.qty) for l in g] == [("C", 0.35, -1), ("P", -0.35, "gamma_neutral")]
    b = legs_for("backspread", 0.25)
    assert [(l.type, l.delta, l.qty) for l in b] == [("P", -0.50, -1), ("P", -0.25, "gamma_neutral")]
    assert [(l.type, l.delta, l.qty) for l in legs_for("small_put", 0.35)] == [("P", -0.35, 1)]


def test_plan_holds_spy_in_risk_on_and_the_structure_in_risk_off():
    ts = pd.DatetimeIndex(["2015-03-02 15:30", "2015-04-01 15:30", "2015-05-01 15:30", "2015-06-01 15:30",
                           "2015-07-01 15:30"])
    rows = pd.DataFrame({"risk_on": [1, 0, 0, 1, 0]}, index=ts)
    assert plan("collar", rows, list(ts)) == (["stock", "opt+stock", "opt+stock", "stock", "opt+stock"], [1] * 5)
    assert plan("gn_collar", rows, list(ts))[0] == ["stock", "opt+stock", "opt+stock", "stock", "opt+stock"]
    assert plan("backspread", rows, list(ts))[0] == ["stock", "opt", "opt", "stock", "opt"]
    assert plan("small_put", rows, list(ts))[0] == ["stock", "opt", "cash", "stock", "opt"]  # first expiry only
    assert plan("tbills", rows, list(ts))[0] == ["stock", "cash", "cash", "stock", "cash"]


def test_build_sizes_and_rules(daily_store):
    days = daily_store.calendar.normalize().unique()
    st = pd.Series(1.0, index=days)
    st.loc["2015-06-01":"2015-06-30"] = 0.0
    for name in STRUCTURES:
        s = build(st, daily_store, name, "1m", 0.25, start="2015-03-02", end="2015-09-30")
        assert isinstance(s.sizing, Delta if name == "small_put" else Contracts)
        off = s.leg_rule(pd.Series({"risk_on": 0}))
        assert off == legs_for(name, 0.25)
        assert len(s.leg_rule(pd.Series({"risk_on": 1}))) == 1
    assert build(st, daily_store, "small_put", "1m", 0.25).sizing.frac == pytest.approx(0.3)
