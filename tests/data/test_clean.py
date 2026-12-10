from pathlib import Path

import numpy as np
import pandas as pd

from optbt.data.clean import clean_contract

FIX = Path(__file__).resolve().parents[1] / "fixtures"


def _load(name: str) -> pd.DataFrame:
    return pd.read_parquet(FIX / name).sort_values("ts").reset_index(drop=True)


def test_persistent_stub_run_is_removed():
    # 12 snapshots of bid 0 / ask 4.99 (an adjusted-root quote in the extracted file) before the 2015-12-01 roll exit
    df = _load("legacy4_P186_2016-01-15.parquet")
    cal = pd.DatetimeIndex(df.ts.unique())
    out = clean_contract(df, cal)
    run = df.ts[(df.bid == 0) & (df.ask > 4)]
    assert len(run) == 12
    assert out.loc[run, "stub"].all()
    assert out.loc[pd.Timestamp("2015-12-01 15:30"), "mid"] <= 0.70
    assert out.loc[pd.Timestamp("2015-12-01 15:30"), "mid"] == out.loc[pd.Timestamp("2015-11-27 13:15"), "mid"]
    assert out.loc[pd.Timestamp("2015-12-01 15:30"), "stale_days"] == 12


def test_halt_day_stub_all_clock():
    df = _load("legacy4_C181_2013-10-19.parquet")
    out = clean_contract(df, pd.DatetimeIndex(df.ts.unique()))
    day = out.loc["2013-08-22"]
    assert list(day.stub) == [False, False, True, True, True, True]
    assert day.mid.iloc[-1] == day.mid.iloc[1] == 0.045


def test_halt_day_stub_daily_clock():
    df = _load("legacy4_C181_2013-10-19.parquet")
    df = df[df.ts.dt.strftime("%H:%M") == "15:30"].reset_index(drop=True)
    out = clean_contract(df, pd.DatetimeIndex(df.ts.unique()))
    assert out.loc[pd.Timestamp("2013-08-22 15:30"), "stub"]
    assert out.loc[pd.Timestamp("2013-08-22 15:30"), "mid"] == 0.035


def _synthetic(bids, asks, start="2020-01-02 15:30"):
    ts = pd.date_range(start, periods=len(bids), freq="B") 
    return pd.DataFrame(dict(ts=ts, expiry="2020-03-20", type="P", strike=300.0, bid=bids, ask=asks, iv=0.2,
                             delta=-0.1, gamma=0.01, vega=0.2, theta=-0.01))


def test_stale_days_counts_missing_and_stub():
    cal = pd.date_range("2020-01-02 15:30", periods=7, freq="B")
    df = _synthetic([1.0, 1.0, 1.0, 1.0, 0.0, 1.0], [1.1, 1.1, 1.1, 1.1, 5.0, 1.1])
    df["ts"] = cal[[0, 1, 2, 3, 5, 6]]  # no row at all on cal[4]; a stub on cal[5]
    out = clean_contract(df, cal)
    assert list(out.stale_days) == [0, 0, 0, 0, 1, 2, 0]
    assert list(out.stub) == [False] * 5 + [True, False]
    assert np.isclose(out.mid.iloc[5], 1.05)


def test_no_quote_rows_are_missing_not_zero():
    df = _synthetic([1.0, 1.0, 1.0, 0.0], [1.1, 1.1, 1.1, 0.0])
    out = clean_contract(df, pd.DatetimeIndex(df.ts))
    assert out.mid.iloc[-1] == 1.05 and out.stale_days.iloc[-1] == 1


def test_window_ends_at_expiry():
    df = _synthetic([1.0] * 3, [1.1] * 3, start="2020-03-18 15:30")
    cal = pd.date_range("2020-03-18 15:30", periods=5, freq="B")
    out = clean_contract(df, cal)
    assert out.index.max() == pd.Timestamp("2020-03-20 15:30")


def test_zero_vendor_greeks_are_carried_not_used():
    df = _synthetic([1.0, 1.0, 1.0, 1.2], [1.1, 1.1, 1.1, 1.3])
    df.loc[3, ["iv", "delta", "gamma", "vega", "theta"]] = 0.0  # vendor greeks missing on a quoted row
    out = clean_contract(df, pd.DatetimeIndex(df.ts))
    assert out.mid.iloc[-1] == 1.25 and out.stale_days.iloc[-1] == 0      # the quote itself is used
    assert out.delta.iloc[-1] == -0.1 and out.iv.iloc[-1] == 0.2           # greeks carried from the last valid row
