import numpy as np
import pandas as pd
import pytest

from optbt.rv.engine import CostModel, Leg, run

ZERO = CostModel(body=0, shoulder=0, wing=0, min_half_spread=0, commission=0, hedge_bp=0)
E = pd.Timestamp("2020-01-17")
DAYS = pd.to_datetime(["2020-01-06", "2020-01-07", "2020-01-08", "2020-01-09", "2020-01-10", "2020-01-13",
                       "2020-01-17", "2020-01-21"])


def panel(prices, spots, deltas=None, root="AAA", K=100.0, typ="C", drop=()):
    rows = []
    for i, d in enumerate(DAYS[:len(prices)]):
        if i in drop or d > E:
            p = None
        else:
            p = prices[i]
        base = dict(day=d, root=root, F=spots[i], spot=spots[i], td=max(1, (E - d).days), T=0.05, iv=0.2, gamma=0.01,
                    vega=10.0, split=False, volume=10)
        if p is not None:
            rows.append(dict(base, expiry=E, type=typ, strike=K, ref=float(p),
                             delta=(deltas[i] if deltas else 0.5)))
        rows.append(dict(base, expiry=pd.Timestamp("2020-03-20"), type="P", strike=50.0, ref=0.01, delta=-0.001))
    return pd.DataFrame(rows)


class Once:
    """Buy `qty` of the AAA 100 call at the first close, then hold."""
    roots = ["AAA"]

    def __init__(self, qty=1.0):
        self.qty, self.done = qty, False

    def on_close(self, ctx):
        if self.done:
            return None
        self.done = True
        return [Leg("AAA", E, "C", 100.0, self.qty, "call")]


def test_decide_at_close_fill_next_close_and_mark():
    P = {"AAA": panel([1.0, 1.5, 2.0], [100, 100, 100])}
    R = run(Once(), P, costs=ZERO, hedge=False)
    assert R.daily.nav.tolist() == pytest.approx([1e6, 1e6, 1e6 + 50.0])
    tr = R.trades[R.trades.kind == "trade"]
    assert tr.day.tolist() == [DAYS[1]] and tr.price.tolist() == [1.5]


def test_costs_half_spread_and_commission():
    P = {"AAA": panel([1.0, 1.5, 1.5], [100, 100, 100])}
    R = run(Once(), P, costs=CostModel(body=0.02, commission=0.65, hedge_bp=0), hedge=False)
    assert R.daily.costs.iloc[1] == pytest.approx(0.02 * 1.5 * 100 + 0.65)
    assert R.summary["trades"] == 1


def test_missing_bar_is_retried_next_session():
    P = {"AAA": panel([1.0, 1.5, 1.7, 1.8], [100] * 4, drop=(1,))}
    R = run(Once(), P, costs=ZERO, hedge=False)
    tr = R.trades[R.trades.kind == "trade"]
    assert tr.day.tolist() == [DAYS[2]] and tr.price.tolist() == [1.7]
    assert R.daily.nav.iloc[-1] == pytest.approx(1e6 + 10.0)


def test_delta_hedge_pnl():
    P = {"AAA": panel([1.0, 1.5, 1.5], [100, 100, 101])}
    R = run(Once(), P, costs=ZERO, hedge=True)
    assert R.daily.pnl_hedge.iloc[2] == pytest.approx(-50.0)  # short 50 shares, spot +1


def test_expiry_settles_at_intrinsic_vs_spot():
    prices = [1.0, 1.5, 2.0, 2.0, 2.0, 2.0, 4.0, None]
    spots = [100, 100, 100, 100, 100, 100, 103.0, 103.0]
    P = {"AAA": panel(prices, spots)}
    R = run(Once(), P, costs=ZERO, hedge=False)
    # bought at 1.5, marked 4.0 on expiry-day close, settles at intrinsic 3.0 on that day
    assert R.daily.nav.iloc[-1] == pytest.approx(1e6 + (3.0 - 1.5) * 100)
    assert (R.trades.kind == "expiry").sum() == 1


def test_no_lookahead_perturbing_the_future_keeps_the_past():
    from optbt.rv.strategies import VRPShortStraddle
    rng = np.random.default_rng(0)
    days = pd.bdate_range("2019-01-02", periods=80)
    rows = []
    S = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, len(days))))
    for i, d in enumerate(days):
        for e in (pd.Timestamp("2019-03-15"), pd.Timestamp("2019-04-18"), pd.Timestamp("2019-05-17")):
            if e <= d:
                continue
            for typ in "CP":
                rows.append(dict(day=d, root="AAA", expiry=e.normalize(), type=typ, strike=100.0, ref=3.0 + 0.01 * i,
                                 F=S[i], spot=S[i], td=max(1, (e - d).days * 5 // 7), T=0.08, iv=0.25 + 0.001 * i, delta=0.5 if typ == "C" else -0.5,
                                 gamma=0.01, vega=10.0, split=False, volume=1))
    base = pd.DataFrame(rows)
    pert = base.copy()
    cut = days[50]
    m = pert.day > cut
    pert.loc[m, "ref"] *= 3
    pert.loc[m, "iv"] *= 2
    pert.loc[m, ["F", "spot"]] *= 1.2
    a = run(VRPShortStraddle(root="AAA", rv_window=10, entry=-100.0), {"AAA": base}, costs=CostModel())
    b = run(VRPShortStraddle(root="AAA", rv_window=10, entry=-100.0), {"AAA": pert}, costs=CostModel())
    pd.testing.assert_frame_equal(a.daily.loc[:cut], b.daily.loc[:cut])
    assert not a.daily.loc[days[52]:].equals(b.daily.loc[days[52]:])


def test_tenor_costs_take_precedence_and_extend_past_the_last_bucket():
    c = CostModel(per_root={"X": dict(body=0.5, shoulder=0.5, wing=0.5)}, min_half_spread=0.0,
                  per_tenor={"X": [(10, dict(body=0.01, shoulder=0.02, wing=0.03)), (45, dict(body=0.04, shoulder=0.05, wing=0.06))]})
    assert c.half_spread("X", 10.0, 0.5, 7) == pytest.approx(0.1)
    assert c.half_spread("X", 10.0, -0.2, 90) == pytest.approx(0.5)
    assert c.half_spread("X", 10.0, 0.5) == pytest.approx(5.0)


def test_held_leg_without_a_print_is_marked_and_hedged_on_the_model():
    # deep ITM call: no bar on day 2 while spot falls 10; model mark and delta keep the book hedged
    P = panel([30.0, 30.0, 20.0, 20.0], [130, 130, 120, 120], deltas=[1.0] * 4, drop=(2,))
    R = run(Once(), {"AAA": P}, costs=ZERO, hedge=True)
    d = R.daily
    assert d.pnl_options.iloc[2] == pytest.approx(-1000, abs=15) and d.pnl_hedge.iloc[2] == pytest.approx(1000)
    assert d["delta_net:AAA"].iloc[2] == pytest.approx(0.0, abs=1e-6)
    assert R.summary["model_marks"] >= 1


def test_short_stock_hedge_pays_the_dividend():
    P = panel([30.0, 30.0, 30.0], [130, 130, 128.6], deltas=[1.0] * 3)
    P["div"] = np.where(P.day == DAYS[2], 1.4, 0.0)
    R = run(Once(), {"AAA": P}, costs=ZERO, hedge=True)
    assert R.daily.pnl_hedge.iloc[2] == pytest.approx(0.0, abs=1e-6)
