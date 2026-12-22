import numpy as np
import pandas as pd
import pytest

from optbt.structures.engine import run_many, run_structure
from optbt.structures.market import MarketData
from optbt.structures.spec import StructureError, StructureSpec
from optbt.structures.sweep import AXES, expand
from tests.structures.test_structure_engine import CONDOR, D0, FLAT, Source, View, spec


# ---- rules measured mid to mid, minimum credit ---------------------------------------------------------------------
def test_wide_fills_do_not_trigger_the_stop_by_themselves():
    s = Source([FLAT], [5000.0])
    for frac in (0, 1, 2):
        t = run_structure(spec(exit=dict(stop_loss=.5), fills=dict(spread_frac=frac, commission=0)), s).trades
        assert t.why[0] == "expiry"


def test_rules_fire_at_the_same_time_whatever_the_fill():
    p = FLAT[:5] + [5024.0] * 9
    a, b = (run_structure(spec(exit=dict(stop_loss=1), fills=dict(spread_frac=f, commission=0)), Source([p], [5024.0])).trades for f in (0, 1))
    assert a.why[0] == b.why[0] == "stop" and a.exit_m[0] == b.exit_m[0] and a.points[0] > b.points[0]


def test_minimum_credit():
    s = Source([FLAT], [5000.0])
    c = run_structure(spec(), s).trades.iloc[0]
    pct = 100 * c.premium / (c.premium + c.max_loss)
    assert len(run_structure(spec(entry=dict(time="10:00", min_credit=c.premium - .01, min_credit_pct=pct - .1)), s).trades) == 1
    for k, v in (("min_credit", c.premium + .01), ("min_credit_pct", pct + .1)):
        r = run_structure(spec(entry={"time": "10:00", k: v}), s)
        assert len(r.trades) == 0 and any("credit" in n for n in r.notes)


# ---- market filters ------------------------------------------------------------------------------------------------
@pytest.fixture
def mk(tmp_path):
    d = pd.bdate_range("2024-06-03", "2026-01-30")
    n = len(d)
    pd.DataFrame(dict(Date=d, SPX=4000. + np.arange(n), VIX=np.where(d >= D0, 30., 15.), VIX3M=20.)).to_csv(tmp_path / "indicators.csv", index=False)
    (tmp_path / "signals").mkdir()
    pd.DataFrame(dict(date=["2026-01-23", "2026-01-27"], value=[1, 0])).to_csv(tmp_path / "signals" / "mine.csv", index=False)
    return tmp_path


def test_filters_use_the_previous_close_only(mk):
    m = MarketData(mk)
    assert m.value("vix", D0) == 15 and m.value("vix", D0 + pd.Timedelta(1, "D")) == 30      # VIX jumps on D0: known the next day
    assert m.value("vix_ts", D0) == pytest.approx(.75)
    assert m.value("trend", D0, 50) > 0 and m.value("ret", D0, 5) > 0 and m.value("dd", D0) == 0
    s = Source([FLAT] * 3, [5000.0] * 3)
    r = run_structure(spec(filters=[dict(var="vix", op="<", value=20)]), s, market=m)
    assert r.trades.entry.tolist() == [D0] and any("filter" in n for n in r.notes)


def test_own_signal_file_works_from_the_next_session(mk):
    m, s = MarketData(mk), Source([FLAT] * 4, [5000.0] * 4)          # dated Fri 23 = 1, Tue 27 = 0
    r = run_structure(spec(filters=[dict(var="file:mine", op=">", value=.5)]), s, market=m)
    assert [d.day for d in r.trades.entry] == [26, 27]


def test_regime_history_file_is_read_as_exported(mk):
    pd.DataFrame(dict(date=["2026-01-23", "2026-01-26"], spx=1, riskOff=[False, True], probability=[.1, .9])).to_csv(mk / "signals" / "regime.csv", index=False)
    m = MarketData(mk)
    assert m.value("file:regime", D0) == 0 and m.value("file:regime", D0 + pd.Timedelta(1, "D")) == 1


def test_filter_errors(mk):
    with pytest.raises(StructureError):
        StructureSpec.from_dict(dict(legs=CONDOR, filters=[dict(var="moon", op=">", value=1)]))
    with pytest.raises(StructureError):
        run_structure(spec(filters=[dict(var="file:nope", op=">", value=1)]), Source([FLAT], [5000.0]), market=MarketData(mk))
    with pytest.raises(StructureError):
        run_structure(spec(filters=[dict(var="vix", op=">", value=1)]), Source([FLAT], [5000.0]))


# ---- delta hedge ---------------------------------------------------------------------------------------------------
class BSView(View):
    """0DTE options priced by Black-Scholes at 20% on the given path"""
    def tau(self, e): return np.maximum(len(self.m) - 1 - np.arange(len(self.m)), 0) / (len(self.m) - 1) / 252

    def _p(self, t, k):
        from optbt.pricing.bs import bs_price
        T = self.tau(None)
        i = np.maximum(self._F - k, 0) if t == "C" else np.maximum(k - self._F, 0)
        return np.where(T > 0, bs_price(self._F, np.full(len(T), float(k)), np.maximum(T, 1e-9), .2, 0., 0., np.full(len(T), t)), i)


class BSSource(Source):
    def view(self, day, ex): return BSView(day, self.p[self._d.index(day)], self.s[self._d.index(day)])


STRAD = [dict(type="P", qty=-1, by="points", value=0), dict(type="C", qty=-1, by="points", value=0)]


def strad(hedge=None, legs=STRAD):
    return spec(legs=legs, size=dict(kind="contracts", value=1), hedge=hedge or {})


def test_hedged_stock_like_package_has_no_market_risk():
    """long call, short put at one strike = the forward: hedged once, the result is only the hedge cost"""
    legs = [dict(type="C", qty=1, by="points", value=0), dict(type="P", qty=-1, by="points", value=0)]
    s = BSSource([[5000.] * 3 + [5040.] * 11], [5055.0])
    r = run_structure(strad(dict(mode="band", band=.05, cost=.1), legs), s).trades.iloc[0]
    assert r.points == pytest.approx(-.2, abs=.02) and r.hedges == 1 + 1                     # in and out, 0.1 each
    assert run_structure(strad(None, legs), s).trades.points[0] == pytest.approx(55, abs=.01)


def test_hedging_cuts_the_risk_of_a_short_straddle():
    rng = np.random.default_rng(3)
    P = [5000 * np.exp(np.r_[0, np.cumsum(rng.normal(0, .2 / 252 ** .5 / 13 ** .5, 13))]) for _ in range(40)]
    s = BSSource(P, [p[-1] for p in P])
    a, b = (run_structure(strad(h), s) for h in (None, dict(mode="interval", every=30, cost=0)))
    assert b.trades.points.std() < .55 * a.trades.points.std()
    d = b.daily.ret * b.daily.nav.shift(fill_value=1e6)
    assert d.sum() == pytest.approx(b.trades.pnl.sum(), abs=1e-6)                            # the account and the trade list agree


def test_hedge_does_not_see_the_future():
    p = [5000., 5001, 5003, 5002, 5010, 5012, 5015, 5011, 5009, 5007, 5006, 5005, 5004, 5003]
    q = p[:7] + [5200.] * 7
    a, b = (run_structure(strad(dict(mode="band", band=.02, cost=0)), BSSource([p, x], [5003., x[-1]])).daily.ret for x in (p, q))
    assert a.iloc[0] == b.iloc[0]


def test_bad_hedges():
    for h in (dict(mode="x"), dict(mode="band", band=0), dict(mode="interval", every=0)):
        with pytest.raises(StructureError):
            strad(h)


# ---- sweep ---------------------------------------------------------------------------------------------------------
def test_run_many_equals_one_by_one():
    s = BSSource([FLAT[:6] + [5000. + 7 * i] * 8 for i in range(5)], [5000. + 7 * i for i in range(5)])
    S = [spec(exit=dict(stop_loss=x)) for x in (0, 1)] + [spec(exit=dict(take_profit=.5)), strad(None)] + [spec(hedge=dict(mode="band", band=b)) for b in (.01, .05)]
    for one, many in zip([run_structure(x, s) for x in S], run_many(S, s)):
        pd.testing.assert_frame_equal(one.daily, many.daily)
        pd.testing.assert_frame_equal(one.trades, many.trades)


def test_expand_changes_only_what_it_says():
    base = dict(legs=[dict(type="P", qty=-1, by="delta", value=.15), dict(type="P", qty=1, by="offset", ref=1, value=-10), dict(type="C", qty=-1, by="delta", value=.15),
                      dict(type="C", qty=1, by="offset", ref=3, value=10)], dte=dict(target=7, min=5, max=9), exit=dict(stop_loss=2))
    X = expand(base, [dict(key="short_delta", values="0.1, 0.2"), dict(key="wing", values="5 10 25")])
    assert len(X) == 6 and X[0][0] == dict(short_delta=.1, wing=5)
    d = X[5][1]
    assert [l["value"] for l in d["legs"]] == [.2, -25, .2, 25] and d["exit"] == dict(stop_loss=2) and base["legs"][0]["value"] == .15
    assert expand(base, [dict(key="dte", values="30")])[0][1]["dte"] == dict(target=30, min=28, max=32)
    assert expand(base, [dict(key="exit_time", values="14:00")])[0][1]["exit"]["mode"] == "time"
    for bad in ([dict(key="nope", values="1")], [dict(key="wing", values="")], [dict(key="wing", values=" ".join(map(str, range(1, 60)))), dict(key="stop_loss", values=" ".join(map(str, range(9))))]):
        with pytest.raises(StructureError):
            expand(base, bad)
    assert all(AXES[k]["label"] for k in AXES)
