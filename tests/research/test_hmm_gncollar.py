import pandas as pd

from optbt.research.studies.hmm_gncollar import CELLS, build, plan


def test_cells_cover_the_grid():
    assert len(CELLS) == 24 and {c[2] for c in CELLS} == {"riskoff", "always"} and {c[3] for c in CELLS} == {"none", "skew"}


def test_plan_by_use_and_filter():
    ts = pd.DatetimeIndex(["2015-03-02 15:30", "2015-04-01 15:30", "2015-05-01 15:30", "2015-06-01 15:30"])
    rows = pd.DataFrame({"risk_on": [1, 0, 0, 1], "skew_ok": [True, True, False, False]}, index=ts)
    assert plan("riskoff", "none", rows, list(ts)) == ["stock", "opt+stock", "opt+stock", "stock"]
    assert plan("riskoff", "skew", rows, list(ts)) == ["stock", "opt+stock", "cash", "stock"]
    assert plan("always", "none", rows, list(ts)) == ["opt+stock"] * 4
    assert plan("always", "skew", rows, list(ts)) == ["opt+stock", "opt+stock", "stock", "stock"]
    assert plan("riskoff", "base", rows, list(ts)) == ["stock", "cash", "cash", "stock"]
    assert plan("always", "base", rows, list(ts)) == ["stock"] * 4


def test_build_collar_legs(daily_store):
    days = daily_store.calendar.normalize().unique()
    st = pd.Series(1.0, index=days)
    F = pd.DataFrame({"put_skew_rk": 0.4}, index=daily_store.calendar)
    s = build(st, F, daily_store, 0.25, "3m", "always", start="2015-03-02", end="2015-09-30")
    assert s.leg_rule is None and s.legs[0].delta == -0.25 and s.legs[1].gamma_match and s.legs[1].qty == -1
    assert s.signals.skew_ok.all()
    r = build(st, F, daily_store, 0.25, "2m", "riskoff", start="2015-03-02", end="2015-09-30")
    assert r.leg_rule(pd.Series({"risk_on": 0})) == s.legs
