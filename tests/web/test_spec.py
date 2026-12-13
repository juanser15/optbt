import pytest

from optbt.spec.rules import ExitAt
from optbt.spec.strategy import Daily, Monthly, NearestExpiry, NearestMonthly
from optbt.web.spec import SpecError, strategy_from_dict

BASE = {"underlying": "SPY", "schedule": {"kind": "monthly"}, "tenor": {"kind": "nearest_monthly", "min_dte": 28},
        "legs": [{"type": "C", "by": "delta", "value": 0.4, "qty": 1},
                 {"type": "P", "by": "delta", "value": -0.4, "qty": 1},
                 {"type": "C", "by": "delta", "value": 0.15, "qty": "gamma_neutral"},
                 {"type": "P", "by": "delta", "value": -0.15, "qty": "gamma_neutral"}],
        "contracts": 1, "hedge": "none"}


def test_overlay_spec_builds_the_same_strategy_as_the_example():
    import runpy
    ex = runpy.run_path("examples/strategies/body40-wings15-gammaneutral-unhedged-v1.py")["strategy"]
    assert strategy_from_dict(BASE).config_hash() == ex.config_hash()


def test_zero_dte_spec():
    d = dict(BASE, schedule={"kind": "daily", "time": "10:30"}, tenor={"kind": "nearest_expiry", "min_dte": 0},
             legs=[{"type": "P", "by": "moneyness", "value": 0.99, "qty": -1}], settle="close",
             exit={"take_profit": 0.5, "stop_loss": ""})
    s = strategy_from_dict(d)
    assert s.schedule == Daily("10:30") and s.tenor == NearestExpiry(0) and s.settle == "close"
    assert s.rules == (ExitAt(take_profit=0.5, stop_loss=None),)


@pytest.mark.parametrize("patch,field", [
    ({"schedule": {"kind": "weekly"}}, "schedule.kind"),
    ({"schedule": {"kind": "daily", "time": "25:00"}}, "schedule.time"),
    ({"tenor": {"kind": "nearest_monthly", "min_dte": "x"}}, "tenor.min_dte"),
    ({"legs": []}, "legs"),
    ({"legs": [{"type": "C", "by": "delta", "value": -0.3, "qty": 1}]}, "legs[0].value"),
    ({"legs": [{"type": "X", "by": "delta", "value": 0.3, "qty": 1}]}, "legs[0].type"),
    ({"legs": [{"type": "C", "by": "delta", "value": 0.3, "qty": "zero_premium"}]}, "legs"),
    ({"hedge": "hourly"}, "hedge"),
])
def test_errors_name_the_field(patch, field):
    with pytest.raises(SpecError) as e:
        strategy_from_dict(dict(BASE, **patch))
    assert e.value.field == field


def test_monthly_opex_schedule():
    from optbt.spec.strategy import Monthly
    s = strategy_from_dict(dict(BASE, schedule={"kind": "monthly_opex"}))
    assert s.schedule == Monthly(day="opex")
