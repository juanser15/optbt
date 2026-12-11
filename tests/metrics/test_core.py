import numpy as np
import pandas as pd

from optbt.metrics.core import annual_returns, drawdown, equity, rolling_sharpe, summarize, to_daily


def test_summarize_constant_growth():
    days = pd.bdate_range("2020-01-01", periods=253)
    acct = pd.Series(0.0004, index=days)
    cash = pd.Series(0.0001, index=days)
    m = summarize(acct, cash, trades=12)
    assert m["vol"] == 0.0 and np.isnan(m["sharpe"]) and np.isnan(m["sortino"])
    assert m["max_dd"] == 0.0 and m["trades"] == 12 and m["max_dd_days"] == 0
    yrs = (days[-1] - days[0]).days / 365.25
    assert abs(m["cagr"] - ((1.0004 ** 253) ** (1 / yrs) - 1)) < 1e-12
    assert m["start"] == days[0] and m["end"] == days[-1]


def test_summarize_known_drawdown_and_sharpe():
    days = pd.bdate_range("2021-01-01", periods=4)
    acct = pd.Series([0.10, -0.20, 0.05, 0.0], index=days)
    cash = pd.Series(0.0, index=days)
    m = summarize(acct, cash)
    assert abs(m["max_dd"] - (0.8 - 1)) < 1e-12  # peak 1.10, trough 0.88
    ex = acct.to_numpy()
    assert abs(m["sharpe"] - ex.mean() / ex.std(ddof=1) * np.sqrt(252)) < 1e-12
    assert abs(m["vol"] - ex.std(ddof=1) * np.sqrt(252)) < 1e-12
    assert m["trades"] is None
    assert abs(m["calmar"] - m["cagr"] / 0.2) < 1e-12


def test_sharpe_is_on_excess_over_cash():
    days = pd.bdate_range("2021-01-01", periods=5)
    acct = pd.Series([0.01, -0.01, 0.02, 0.0, 0.01], index=days)
    cash = pd.Series(0.001, index=days)
    m = summarize(acct, cash)
    assert abs(m["sharpe"] - (acct - cash).mean() / acct.std() * np.sqrt(252)) < 1e-12


def test_to_daily_sums_snapshots():
    s = pd.Series([0.01, 0.02, -0.005],
                  index=pd.to_datetime(["2022-03-01 10:00", "2022-03-01 15:30", "2022-03-02 15:30"]))
    d = to_daily(s)
    assert list(d.round(12)) == [0.03, -0.005] and (d.index == d.index.normalize()).all()


def test_snapshot_stamped_input_equals_daily_sum():
    s = pd.Series([0.01, 0.02, -0.005, 0.004],
                  index=pd.to_datetime(["2022-03-01 10:00", "2022-03-01 15:30", "2022-03-02 15:30", "2022-03-03 15:30"]))
    cash = pd.Series(0.0, index=pd.to_datetime(["2022-03-01", "2022-03-02", "2022-03-03"]))
    a, b = summarize(s, cash), summarize(to_daily(s), cash)
    for k in ("cagr", "vol", "sharpe", "max_dd"):
        assert abs(a[k] - b[k]) < 1e-12


def test_annual_returns_compound_within_year():
    days = pd.to_datetime(["2020-12-30", "2020-12-31", "2021-01-04"])
    a = annual_returns(pd.Series([0.1, 0.1, -0.5], index=days))
    assert abs(a[2020] - 0.21) < 1e-12 and abs(a[2021] + 0.5) < 1e-12


def test_max_dd_days():
    days = pd.bdate_range("2021-01-01", periods=7)
    # equity: 1.1, 1.0, 0.9, 1.0, 1.2, 1.1, 1.2 -> longest stretch below a prior peak = 3 days (days 2-4)
    eq = pd.Series([1.1, 1.0, 0.9, 1.0, 1.2, 1.1, 1.2], index=days)
    acct = eq.pct_change().fillna(0.1)
    m = summarize(acct, pd.Series(0.0, index=days))
    assert m["max_dd_days"] == 3


def test_beta_corr_vs_spy():
    days = pd.bdate_range("2021-01-01", periods=50)
    spy = pd.Series(np.random.default_rng(0).normal(0, 0.01, 50), index=days)
    m = summarize(2 * spy, pd.Series(0.0, index=days), spy=spy)
    assert abs(m["beta"] - 2) < 1e-12 and abs(m["corr"] - 1) < 1e-12


def test_months_and_equity_helpers():
    days = pd.to_datetime(["2021-01-29", "2021-02-01", "2021-02-26", "2021-03-01"])
    acct = pd.Series([0.1, -0.05, -0.05, 0.02], index=days)
    m = summarize(acct, pd.Series(0.0, index=days))
    assert abs(m["worst_month"] - (0.95 * 0.95 - 1)) < 1e-12
    assert abs(m["pct_pos_months"] - 2 / 3) < 1e-12
    eq = equity(acct)
    assert abs(eq.iloc[0] - 1.1) < 1e-12 and abs(drawdown(eq).min() - (eq.min() / 1.1 - 1)) < 1e-12


def test_rolling_sharpe_window():
    days = pd.bdate_range("2021-01-01", periods=300)
    acct = pd.Series(np.random.default_rng(1).normal(0.0005, 0.01, 300), index=days)
    cash = pd.Series(0.0001, index=days)
    rs = rolling_sharpe(acct, cash, window=252)
    assert rs.iloc[:251].isna().all()
    w = acct.iloc[-252:]
    assert abs(rs.iloc[-1] - (w - 0.0001).mean() / w.std() * np.sqrt(252)) < 1e-12


def test_first_day_loss_counts_as_drawdown():
    days = pd.bdate_range("2021-01-04", periods=4)
    m = summarize(pd.Series([-0.05, 0.0, 0.0, 0.0], index=days), pd.Series(0.0, index=days))
    assert abs(m["max_dd"] + 0.05) < 1e-12 and m["max_dd_days"] == 4
