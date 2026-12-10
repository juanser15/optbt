import pandas as pd
import pytest

from optbt.spec.rules import DeltaTrigger, GainTrigger, KeepIf, MinResetGap, NoResetBelowDTE, VolTrigger
from optbt.spec.strategy import (Budget, Contracts, Costs, FromSchedule, Hedge, Leg, Monthly, NearestMonthly, Premium,
                                 RollDates, Strategy, TargetDTE, TenorRule)


def _p10(**kw):
    base = dict(underlying="SPY", schedule=RollDates(dates=("2015-01-02",), expiries=("2015-03-20",)),
                legs=(Leg("P", delta=-0.10),), tenor=FromSchedule(), sizing=Contracts(1))
    base.update(kw)
    return Strategy(**base)


def test_config_hash_changes_with_param():
    a, b = _p10(), _p10()
    assert a.config_hash() == b.config_hash() and len(a.config_hash()) == 12
    assert _p10(legs=(Leg("P", delta=-0.05),)).config_hash() != a.config_hash()
    assert _p10(costs=Costs(spread_frac=0.5)).config_hash() != a.config_hash()
    assert _p10(rules=(DeltaTrigger(add=0.20),)).config_hash() != _p10(rules=(DeltaTrigger(),)).config_hash()


def test_config_hash_tracks_function_source():
    f1 = lambda ts, row, notional: 0.001 * notional  # noqa: E731
    f2 = lambda ts, row, notional: 0.002 * notional  # noqa: E731
    assert _p10(sizing=Budget(f1)).config_hash() != _p10(sizing=Budget(f2)).config_hash()


def test_config_hash_tracks_signal_data():
    s1 = pd.DataFrame({"term": [0.9, 1.1]}, index=pd.to_datetime(["2015-01-02", "2015-01-05"]))
    s2 = s1.assign(term=[0.9, 1.2])
    assert _p10(signals=s1).config_hash() != _p10(signals=s2).config_hash()


_SCALE = 0.001


def _mk_rule(col):
    def rule(row):
        return (Leg("P", delta=-0.10 if row[col] > 0 else -0.05),)
    return rule


def test_config_hash_tracks_closure_values():
    # same source, different captured value: must not collide (D2 vs D2b shared a hash)
    assert _p10(leg_rule=_mk_rule("put_skew_rk")).config_hash() != _p10(leg_rule=_mk_rule("rel_skew_rk")).config_hash()
    assert _p10(leg_rule=_mk_rule("a")).config_hash() == _p10(leg_rule=_mk_rule("a")).config_hash()


def test_config_hash_tracks_referenced_globals(monkeypatch):
    import sys
    f = lambda ts, row, notional: _SCALE * notional  # noqa: E731
    h1 = _p10(sizing=Budget(f)).config_hash()
    monkeypatch.setattr(sys.modules[__name__], "_SCALE", 0.002)
    assert _p10(sizing=Budget(f)).config_hash() != h1


def test_config_hash_follows_called_helpers(monkeypatch):
    import sys
    g = lambda ts, row, notional: _mk_rule("x") and _SCALE * notional  # noqa: E731
    h1 = _p10(sizing=Budget(g)).config_hash()
    monkeypatch.setattr(sys.modules[__name__], "_SCALE", 0.003)
    assert _p10(sizing=Budget(g)).config_hash() != h1


def test_config_hash_is_deterministic_across_processes():
    import subprocess
    import sys
    code = ("from tests.spec.test_spec import _p10, _mk_rule; import functools;"
            "from optbt.spec.strategy import Budget;"
            "print(_p10(leg_rule=_mk_rule('a'), sizing=Budget(functools.partial(lambda k, ts, row, n: k * n, 0.001)))"
            ".config_hash())")
    a, b = (subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
            for _ in range(2))
    assert a == b and len(a.strip()) == 12

def test_is_static():
    assert _p10().is_static()
    assert not _p10(rules=(GainTrigger(),)).is_static()
    assert not _p10(sizing=Premium(0.001)).is_static()
    assert not _p10(legs=(Leg("P", delta=-0.35, qty=-1), Leg("P", delta=-0.10, qty="zero_premium"))).is_static()
    assert not _p10(hooks={"on_roll": print}).is_static()
    assert not _p10(tenor=TenorRule(lambda row: FromSchedule())).is_static()


def test_leg_requires_one_selector():
    with pytest.raises(ValueError):
        Leg("P")
    with pytest.raises(ValueError):
        Leg("P", delta=-0.1, strike=100.0)
    with pytest.raises(ValueError):
        Leg("X", delta=0.1)
    with pytest.raises(ValueError):
        Leg("P", delta=-0.1, qty="lots")


def test_defaults_match_studies():
    c = Costs()
    assert (c.spread_frac, c.per_contract, c.stock_per_share, c.stock_half_spread) == (0.25, 0.65, 0.0035, True)
    assert DeltaTrigger().add == 0.25 and GainTrigger().mult == 4.0 and VolTrigger().above == 1.05
    assert MinResetGap().days == 7 and NoResetBelowDTE().days == 10 and KeepIf(lambda r: True).min_dte == 40
    assert Hedge().mode == "none" and Monthly().day == "first_trading"
    assert TargetDTE(91).dte == 91 and NearestMonthly(35).min_dte == 35
