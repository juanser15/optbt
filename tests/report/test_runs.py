import json

import numpy as np
import pandas as pd
import pytest

from optbt.report.runs import Run, from_accounts, from_overlay_returns, from_run_dir, parse_spec, spy_run


class FakeMarket:
    def __init__(self, days):
        days = pd.DatetimeIndex(days)
        self.close_series = pd.Series(np.linspace(100, 110, len(days)), index=days)
        self.dividends = pd.Series(0.0, index=days)
        self.rate_series = pd.Series(0.03, index=days)


DAYS = pd.bdate_range("2022-03-01", periods=6)


@pytest.fixture
def market():
    return FakeMarket(DAYS)


def test_from_run_dir_account_is_cash_plus_overlay(tmp_path, market):
    d = tmp_path / "p10-v1"
    d.mkdir()
    stamps = DAYS[:3] + pd.Timedelta("15h30min")
    pd.DataFrame({"ret": [0.01, 0.0, -0.01]}, index=stamps).to_parquet(d / "daily.parquet")
    (d / "metrics.json").write_text(json.dumps({"n_option_trades": 5, "n_stock_trades": 2}))
    (d / "meta.json").write_text(json.dumps({"config_hash": "abc"}))
    r = from_run_dir(d, market)
    assert isinstance(r, Run) and r.name == "p10-v1" and r.trades == 7 and r.tag == "posthoc"
    assert np.allclose(r.acct.to_numpy(), np.array([0.01, 0.0, -0.01]) + 0.03 / 252)
    assert (r.acct.index == DAYS[:3]).all() and r.meta["config_hash"] == "abc"


def test_from_accounts_drops_leading_nan_and_rejects_interior_nan(tmp_path, market):
    p = tmp_path / "accounts.parquet"
    pd.DataFrame({"A": [np.nan, 100.0, 110.0, 99.0, 99.0, 100.0],
                  "B": [100.0, 101.0, np.nan, 102.0, 103.0, 104.0]}, index=DAYS).to_parquet(p)
    (a,) = from_accounts(p, {"A": "Strategy A"}, market, trades={"Strategy A": 4})
    assert a.name == "Strategy A" and a.trades == 4 and a.tag == "prereg"
    assert a.acct.index[0] == DAYS[1] and abs(a.acct.iloc[0]) < 1e-15 and abs(a.acct.iloc[1] - 0.1) < 1e-12
    with pytest.raises(ValueError, match="B"):
        from_accounts(p, {"B": "B"}, market)


def test_from_overlay_returns(tmp_path, market):
    p = tmp_path / "returns.parquet"
    pd.DataFrame({"S1": [0.0, 0.01, -0.02, 0.0, 0.0, 0.01]}, index=DAYS).to_parquet(p)
    (r,) = from_overlay_returns(p, {"S1": "S1 label"}, market, trades={"S1 label": 9})
    assert r.tag == "export" and r.trades == 9 and abs(r.acct.iloc[1] - (0.01 + 0.03 / 252)) < 1e-12


def test_spy_run_is_benchmark(market):
    s = spy_run(market, DAYS)
    assert s.tag == "benchmark" and s.name == "SPY" and s.trades == 1 and len(s.acct) == len(DAYS)


def test_parse_spec():
    assert parse_spec("runs/x-v1") == ("runs/x-v1", None, None)
    assert parse_spec("a.parquet:COL") == ("a.parquet", "COL", None)
    assert parse_spec("a.parquet:COL=My label") == ("a.parquet", "COL", "My label")
    assert parse_spec("a.parquet:HMM_4m_d80:options=Opt=80") == ("a.parquet", "HMM_4m_d80:options", "Opt=80")
