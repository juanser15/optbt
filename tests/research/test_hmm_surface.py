import numpy as np
import pandas as pd
import pytest

from optbt.research.studies.hmm_surface import TENORS, build, load_regimes, plans, richness


@pytest.fixture
def xlsx(tmp_path):
    p = tmp_path / "r.xlsx"
    pd.DataFrame({"date": pd.to_datetime(["2015-03-02", "2015-03-03", "2015-03-04", "2015-03-06"]),
                  "spx": [1, 2, 3, 4], "riskOff": [False, True, True, False],
                  "probability": [0.1, 0.9, 0.8, 0.2]}).to_excel(p, index=False)
    return p


def test_load_regimes_maps_riskoff_to_states(xlsx):
    days = pd.DatetimeIndex(["2015-02-27", "2015-03-02", "2015-03-03", "2015-03-04", "2015-03-05", "2015-03-06"])
    st = load_regimes(xlsx, days)
    assert st.index.equals(days)
    assert pd.isna(st["2015-02-27"]) and st["2015-03-02"] == 1 and st["2015-03-03"] == 0 and st["2015-03-04"] == 0
    assert pd.isna(st["2015-03-05"]) and st["2015-03-06"] == 1  # a day the file lacks stays unknown


def test_load_regimes_rejects_bad_files(tmp_path):
    p = tmp_path / "bad.xlsx"
    pd.DataFrame({"date": pd.to_datetime(["2015-03-02", "2015-03-02"]), "riskOff": [False, True]}).to_excel(p, index=False)
    with pytest.raises(ValueError, match="duplicate"):
        load_regimes(p, pd.DatetimeIndex(["2015-03-02"]))
    pd.DataFrame({"date": pd.to_datetime(["2015-03-02"]), "risk": [False]}).to_excel(p, index=False)
    with pytest.raises(ValueError, match="riskOff"):
        load_regimes(p, pd.DatetimeIndex(["2015-03-02"]))


def test_richness_averages_the_side_ranks_and_is_causal():
    i = pd.date_range("2015-01-01", periods=40, freq="D") + pd.Timedelta(15.5, "h")
    rng = np.random.default_rng(0)
    F = pd.DataFrame({"atm1m": rng.uniform(0.1, 0.3, 40), "rv21": rng.uniform(0.1, 0.3, 40),
                      "call_skew_rk": rng.uniform(size=40), "put_skew_rk": rng.uniform(size=40)}, index=i)
    R = richness(F, n=20, min_n=10)
    assert R.vrp_rk.iloc[:10].isna().all() and R.vrp_rk.iloc[10:].notna().all()
    k = 25
    assert R.call_score.iloc[k] == pytest.approx((R.vrp_rk.iloc[k] + F.call_skew_rk.iloc[k]) / 2)
    assert R.rich_put.iloc[k] == bool((R.vrp_rk.iloc[k] + F.put_skew_rk.iloc[k]) / 2 >= 0.5)
    assert not R.rich_call.iloc[:10].any()  # unknown richness -> buy the options
    G = F.copy()
    G.iloc[30:] = G.iloc[30:] * 3  # change the future: the past flags must not move
    pd.testing.assert_frame_equal(richness(G, n=20, min_n=10).iloc[:30], R.iloc[:30])


def test_plans_pick_the_instrument_per_roll():
    rows = pd.DataFrame({"risk_on": [1, 1, 0, 0], "rich_call": [False, True, False, True],
                         "rich_put": [True, False, True, False]},
                        index=pd.DatetimeIndex(["2015-03-02 15:30", "2015-04-01 15:30", "2015-05-01 15:30",
                                                "2015-06-01 15:30"]))
    P = plans(rows, list(rows.index))
    assert P["options"] == (["opt"] * 4, [1, 1, -1, -1])
    assert P["delta_one_short"] == (["stock"] * 4, [1, 1, -1, -1])
    assert P["delta_one_cash"] == (["stock", "stock", "cash", "cash"], [1, 1, -1, -1])
    assert P["switch_short"] == (["opt", "stock", "stock", "opt"], [1, 1, -1, -1])
    assert P["switch_cash"] == (["opt", "stock", "cash", "opt"], [1, 1, -1, -1])


def test_build_uses_the_tenor_rule(daily_store):
    days = daily_store.calendar.normalize().unique()
    st = pd.Series(1.0, index=days)
    st.loc["2015-06-01":"2015-06-30"] = 0.0
    i = daily_store.calendar
    F = pd.DataFrame({"rich_call": False, "rich_put": False}, index=i)
    for tenor, (target, roll_dte, min_dte) in TENORS.items():
        hmm, call = build(st, F, daily_store, tenor, 0.35, start="2015-03-02", end="2015-09-30")
        d = pd.to_datetime(list(hmm.schedule.dates))
        e = pd.to_datetime(list(hmm.schedule.expiries))
        assert ((e - d).days >= roll_dte + 1).all(), tenor
        assert {"risk_on", "rich_call", "rich_put"} <= set(hmm.signals.columns)
        assert call.leg_rule is None and call.legs[0].type == "C" and call.sizing.frac == 1.0
        assert hmm.sizing.frac == 1.0
    assert min((e - d).days) >= 1
