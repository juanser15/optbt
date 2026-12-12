import numpy as np
import pandas as pd
import pytest

from optbt.data.store import ChainStore


@pytest.fixture(scope="module")
def store(store_root, tmp_path_factory):
    return ChainStore(str(store_root), clock="daily", cache_dir=str(tmp_path_factory.mktemp("cache")))


def test_calendar_and_version(store):
    assert len(store.calendar) == 2879
    assert store.calendar[0] == pd.Timestamp("2012-03-01 15:30")
    assert len(store.data_version) == 12


def test_pick_matches_study(store, spyth_root):
    R = pd.read_csv(spyth_root / "rolls.csv")
    R = R[(R.td >= "2012-01-01") & (R.td <= "2019-12-31")]
    assert len(R) == 93  # plan said 92; rolls.csv has 93 roll dates in 2012-2019
    hits = sum(store.pick(pd.Timestamp(f"{r.td} 15:30"), r.exp, "P", -0.10) == r.K_P10 for r in R.itertuples())
    assert hits >= len(R) - 2


def test_pick_none_when_no_two_sided_quote(store):
    assert store.pick(pd.Timestamp("2015-03-02 15:30"), "2099-01-01", "P", -0.10) is None
    assert store.pick(pd.Timestamp("2015-03-01 15:30"), "2015-06-19", "P", -0.10) is None  # not a snapshot


def test_series_cache_roundtrip(store):
    a = store.series("2016-01-15", "P", 186.0)
    assert store.calendar[a.idx[0]] <= pd.Timestamp("2015-11-02 15:30")  # listed before the roll that bought it
    assert np.all(np.diff(a.idx) == 1) and store.calendar[a.idx[-1]] == pd.Timestamp("2016-01-15 15:30")
    fresh = ChainStore(store.root, clock="daily", cache_dir=store.cache_dir)
    b = fresh.series("2016-01-15", "P", 186.0)
    assert fresh.cache_hits == 1
    for f in ("idx", "mid", "spr", "iv", "delta", "gamma", "vega", "theta", "bid", "stale_days", "stub"):
        assert np.array_equal(getattr(a, f), getattr(b, f), equal_nan=True), f


def test_series_missing_contract_is_none(store):
    assert store.series("2016-01-15", "P", 186.25) is None


def test_tenor_helpers(store):
    ts = pd.Timestamp("2015-03-02 15:30")
    ex = store.expiries(ts)
    assert ex == sorted(ex) and all(e >= "2015-03-02" for e in ex)
    e35 = store.nearest_monthly(ts, 35)
    assert (pd.Timestamp(e35) - ts.normalize()).days >= 35
    assert all((pd.Timestamp(e) - ts.normalize()).days < 35 for e in ex if e < e35)
    assert store.target_dte(ts, 91, ex) == min(ex, key=lambda e: abs((pd.Timestamp(e) - ts.normalize()).days - 91))


def test_series_cache_is_keyed_by_cleaning_code(store):
    from optbt.data.clean import CLEAN_VERSION
    assert len(CLEAN_VERSION) == 12
    assert store.cache_root.name == f"{store.data_version}-{CLEAN_VERSION}"


def test_nearest_monthly_is_monthly_and_nearest_expiry_is_any_listed(store, spyth_root):
    from optbt.data.store import is_monthly
    assert is_monthly("2019-07-19") and is_monthly("2013-10-19") and not is_monthly("2019-06-28")
    R = pd.read_csv(spyth_root / "rolls.csv")
    for td in R.td:
        ts = pd.Timestamp(f"{td} 15:30")
        m, e = store.nearest_monthly(ts, 35), store.nearest_expiry(ts, 35)
        assert is_monthly(m) and e <= m
    ts = pd.Timestamp("2023-08-09 15:30")  # a quarter-end (2023-09-29) is the nearest listed expiry >= 50 DTE
    assert store.nearest_expiry(ts, 50) == "2023-09-29" and store.nearest_monthly(ts, 50) == "2023-10-20"


def test_moneyness_pick_survives_missing_vendor_greeks(store):
    # 2022-07-15 and 2022-08-15: every vendor IV/delta is 0 in the chain; quotes are fine
    t = pd.Timestamp("2022-07-15 15:30")
    assert store.pick(t, "2022-08-19", "C", 0.30) is None
    assert store.pick_moneyness(t, "2022-08-19", "C", 1.0, 384.155) == 384.0


def test_series_cache_write_is_atomic(store_root, tmp_path, monkeypatch):
    st = ChainStore(str(store_root), clock="daily", cache_dir=str(tmp_path / "cache"))

    def broken_savez(f, **arrays):  # writes part of the file, then dies (disk full, kill -9 ...)
        f.write(b"PK\x03\x04partial") if hasattr(f, "write") else open(f, "wb").write(b"PK\x03\x04partial")
        raise OSError("disk full")
    monkeypatch.setattr(np, "savez", broken_savez)
    with pytest.raises(OSError):
        st.series("2016-01-15", "P", 186.0)
    assert not list(st.cache_root.glob("*.npz")) and not list(st.cache_root.glob("*.tmp*"))


@pytest.mark.parametrize("expiry,expected", [
    ("2026-06-18", True),    # Juneteenth falls on the third Friday: the monthly moves to Thursday
    ("2027-06-17", True),    # Juneteenth on Saturday is observed Friday Jun 18 (third Friday) -> Thursday
    ("2022-04-14", True),    # Good Friday on the third Friday
    ("2026-05-14", False),   # an ordinary Thursday
    ("2026-06-19", True), ("2015-12-18", True), ("2013-10-19", True),  # unchanged conventions
])
def test_is_monthly_holiday_thursday(expiry, expected):
    from optbt.data.store import is_monthly
    assert is_monthly(expiry) is expected
