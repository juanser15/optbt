import numpy as np
import pandas as pd
import pytest

from optbt.structures.engine import by_event, payoff_min, pick_expiry, run_structure, stats, without, worst
from optbt.structures.spec import StructureError, StructureSpec

D0 = pd.Timestamp("2026-01-26")                 # Monday; Wed 28 Jan is an FOMC day


class View:
    """toy market: every option is worth intrinsic + 1 (0.5 half-spread 0.1) at the forward of that grid point"""
    entry_lag = 1

    def __init__(self, day, F, settle, tv=1.0):
        self.day, self._F, self.settle, self.m, self.tv = day, np.asarray(F, float), settle, np.arange(len(F)) * 30, tv

    def forward(self, e): return self._F

    def _p(self, t, k):
        i = np.maximum(self._F - k, 0) if t == "C" else np.maximum(k - self._F, 0)
        return i + self.tv * np.exp(-np.abs(self._F - k) / 20)

    def chain(self, e, j):
        r = []
        for k in np.arange(4900, 5101, 5.0):
            for t in "CP":
                dl = 1 / (1 + np.exp((k - self._F[j]) / 15))
                r.append((t, k, self._p(t, k)[j], .2, dl if t == "C" else dl - 1))
        return pd.DataFrame(r, columns=["type", "strike", "mid", "iv", "delta"])

    def path(self, legs):
        m = np.array([self._p(t, k) for _, t, k in legs])
        return m, np.full_like(m, 0.1)


class Source:
    def __init__(self, paths, settle, dtes=(0,)):
        self.p, self.s, self.dtes = paths, settle, dtes
        self._d = [D0 + pd.Timedelta(i, "D") for i in range(len(paths))]

    def days(self): return self._d
    def expiries(self, day): return [day + pd.Timedelta(x, "D") for x in self.dtes]
    def view(self, day, ex): return View(day, self.p[self._d.index(day)], self.s[self._d.index(day)])


FLAT = [5000.0] * 14
CONDOR = [dict(type="P", qty=-1, by="points", value=-20), dict(type="P", qty=1, by="offset", ref=1, value=-10),
          dict(type="C", qty=-1, by="points", value=20), dict(type="C", qty=1, by="offset", ref=3, value=10)]


def spec(**kw):
    d = dict(root="SPXW", legs=CONDOR, fills=dict(spread_frac=0, commission=0), size=dict(kind="contracts", value=1), entry=dict(time="10:00"))
    d.update(kw)
    return StructureSpec.from_dict(d)


def test_condor_keeps_the_credit_when_nothing_moves():
    r = run_structure(spec(), Source([FLAT], [5000.0]))
    t = r.trades.iloc[0]
    credit = 2 * (np.exp(-1) - np.exp(-1.5))
    assert t.legs == "-1P4980 +1P4970 -1C5020 +1C5030" and t.why == "expiry"
    assert t.premium == pytest.approx(credit) and t.points == pytest.approx(credit)
    assert t.max_loss == pytest.approx(10 - credit)
    assert r.daily.nav.iloc[-1] == pytest.approx(1e6 + 100 * credit)


def test_full_loss_costs_exactly_the_risk_budget_including_fees():
    s = spec(size=dict(kind="max_loss", value=1), fills=dict(spread_frac=1, commission=0.65))
    r = run_structure(s, Source([FLAT], [5100.0]))
    assert r.trades.ret.iloc[0] == pytest.approx(-0.01) and r.daily.ret.iloc[0] == pytest.approx(-0.01)
    mid = run_structure(spec(), Source([FLAT], [5100.0])).trades.iloc[0]
    assert r.trades.premium.iloc[0] == pytest.approx(mid.premium - 0.4)      # four half-spreads of 0.1


def test_stop_and_touch_fill_one_step_after_the_signal():
    up = [5000.0] * 6 + [5022.0, 5026.0, 5026.0] + [5000.0] * 5
    t = run_structure(spec(exit=dict(touch=True)), Source([up], [5000.0])).trades.iloc[0]
    assert t.why == "touch" and t.exit_m == 7 * 30                          # crossed at 6, filled at 7
    t = run_structure(spec(exit=dict(stop_loss=2)), Source([up], [5000.0])).trades.iloc[0]
    assert t.why == "stop" and t.exit_m == 7 * 30 and t.points < 0
    assert run_structure(spec(exit=dict(stop_loss=1000)), Source([up], [5000.0])).trades.iloc[0].why == "expiry"


def test_take_profit_and_time_exit():
    class Decay(Source):
        def view(self, day, ex):
            v = super().view(day, ex); v.tv = np.linspace(1, 0, 14); return v
    t = run_structure(spec(exit=dict(take_profit=0.5)), Decay([FLAT], [5000.0])).trades.iloc[0]
    assert t.why == "take profit" and t.points >= 0.5 * t.premium
    t = run_structure(spec(exit=dict(mode="time", time="15:00")), Decay([FLAT], [5000.0])).trades.iloc[0]
    assert t.why == "time" and t.exit_m == 330


def test_multi_day_trade_is_marked_daily_and_adds_up():
    src = Source([FLAT, [5010.0] * 14, [5015.0] * 14], [5000.0, 5010.0, 5015.0], dtes=(2,))
    r = run_structure(spec(dte=dict(target=2), entry=dict(time="10:00", weekdays=[0])), src)
    t = r.trades.iloc[0]
    assert len(r.trades) == 1 and t.exit == D0 + pd.Timedelta(2, "D") and t.why == "expiry"
    assert r.contrib.pivot(index="day", columns="id", values="ret").notna().sum().iloc[0] == 3
    assert r.daily.nav.iloc[-1] - 1e6 == pytest.approx(t.pnl)
    assert without(r, [t.id]).abs().max() < 1e-12


def test_one_position_at_a_time_unless_asked():
    src = Source([FLAT] * 3, [5000.0] * 3, dtes=(2,))
    assert run_structure(spec(dte=dict(target=2)), src).daily.open.tolist() == [1, 1, 0]
    r = run_structure(spec(dte=dict(target=2), entry=dict(time="10:00", max_open=3)), src)
    assert r.daily.open.tolist() == [1, 2, 2]


def test_event_filter_entry_and_life():
    src = Source([FLAT] * 3, [5000.0] * 3)
    assert run_structure(spec(), src).trades.events.tolist() == ["", "", "FOMC"]
    assert len(run_structure(spec(skip=dict(events=["FOMC"])), src).trades) == 2
    s2 = Source([FLAT] * 3, [5000.0] * 3, dtes=(2,))
    assert len(run_structure(spec(dte=dict(target=2), skip=dict(events=["FOMC"], scope="life")), s2).trades) == 0
    assert len(run_structure(spec(skip=dict(dates=["2026-01-27"])), src).trades) == 2
    assert by_event(run_structure(spec(), src).trades)["FOMC"]["trades"] == 1


def test_no_look_ahead():
    a = [5000.0] * 14; b = a[:8] + [5060.0] * 6
    ra = run_structure(spec(exit=dict(touch=True)), Source([a, a], [5000.0, 5000.0]))
    rb = run_structure(spec(exit=dict(touch=True)), Source([a, b], [5000.0, 5060.0]))
    assert ra.daily.ret.iloc[0] == rb.daily.ret.iloc[0]
    x, y = ra.trades.iloc[1], rb.trades.iloc[1]
    assert (x.legs, x.premium, x.lots) == (y.legs, y.premium, y.lots) and y.exit_m == 9 * 30


def test_worst_ranks_ties_by_move_and_stats():
    t = pd.DataFrame(dict(id=[1, 2, 3], ret=[-.01, -.01, .002], move=[60., -90, 1], spot=5000.0))
    assert worst(t, 2).id.tolist() == [2, 1]
    s = stats(pd.Series([.01, -.01, .02]))
    assert s["total"] == pytest.approx(1.01 * .99 * 1.02 - 1) and s["max_dd"] == pytest.approx(-.01)


def test_payoff_and_expiry_choice():
    e = D0
    assert payoff_min([(e, "C", 100.0)], np.array([-1.0])) == -np.inf
    assert payoff_min([(e, "P", 100.0), (e, "P", 90.0)], np.array([-1.0, 1.0])) == -10
    ex = [D0 + pd.Timedelta(d, "D") for d in (0, 2, 4, 7)]
    assert pick_expiry(ex, D0, 5, 3, 9) == ex[2] and pick_expiry(ex, D0, 20, 15, 30) is None


@pytest.mark.parametrize("bad,fld", [
    (dict(legs=[]), "legs"), (dict(legs=[dict(type="C", qty=1, by="delta", value=15)]), "legs[0]"),
    (dict(legs=[dict(type="C", qty=1, by="offset", ref=1, value=5)]), "legs[0]"), (dict(entry=dict(time="ten")), "time"),
    (dict(entry=dict(time="15:55"), exit=dict(mode="time", time="15:50")), "time"), (dict(skip=dict(events=["NFP"])), "skip")])
def test_bad_specs_name_the_field(bad, fld):
    with pytest.raises(StructureError) as e:
        spec(**bad)
    assert e.value.field == fld


def test_naked_short_call_needs_other_sizing():
    s = spec(legs=[dict(type="C", qty=-1, by="delta", value=.2)], size=dict(kind="max_loss", value=1))
    with pytest.raises(StructureError):
        run_structure(s, Source([FLAT], [5000.0]))
