import copy

import numpy as np
import pandas as pd
import pytest

from optbt.signals.surface import surface_features

IVCOLS = ["atm1m", "atm3m", "p10", "p25", "c10"]


@pytest.fixture(scope="module")
def feats(daily_store, legacy_market):
    return surface_features(daily_store, legacy_market)


def test_iv_columns_equal_legacy(feats, spyth_root):
    old = pd.read_parquet(spyth_root / "sg_features.parquet")
    new = feats.copy()
    new.index = new.index.normalize()
    common = new.index.intersection(old.index)
    assert len(common) >= 2870
    for c in IVCOLS:
        a, b = new.loc[common, c].to_numpy(), old.loc[common, c].to_numpy()
        assert (np.isnan(a) == np.isnan(b)).all(), c
        assert np.allclose(a[~np.isnan(a)], b[~np.isnan(b)], atol=1e-12, rtol=0), c


def test_rows_are_stamped_at_snapshots(feats, daily_store):
    assert feats.index.equals(daily_store.calendar)
    assert {"rv21", "wing_cost", "put_skew", "call_skew", "rel_skew", "term"} <= set(feats.columns)


def test_rv21_is_causal(daily_store, legacy_market, feats):
    t = pd.Timestamp("2020-02-14 15:30")
    mk = copy.copy(legacy_market)
    sp = legacy_market.spot_series.copy()
    sp[sp.index > t] *= np.random.default_rng(3).uniform(0.5, 2.0, int((sp.index > t).sum()))
    mk.spot_series = sp
    f2 = surface_features(daily_store, mk)
    pd.testing.assert_series_equal(feats.rv21[:t], f2.rv21[:t])
    assert not feats.rv21[t:].iloc[1:].equals(f2.rv21[t:].iloc[1:])


def test_rv21_close_to_close_based(feats, spyth_root):
    old = pd.read_parquet(spyth_root / "sg_features.parquet").rv21
    new = feats.rv21.copy()
    new.index = new.index.normalize()
    a, b = new.to_numpy(), old.reindex(new.index).to_numpy()
    ok = np.isfinite(a) & np.isfinite(b)
    # 15:30-to-15:30 vs close-to-close sampling: median gap 0.8 vol pts, 95th pct 2.9, correlation 0.98
    assert np.median(np.abs(a[ok] - b[ok])) < 0.015 and np.corrcoef(a[ok], b[ok])[0, 1] > 0.95


def test_interp_never_extrapolates_beyond_the_longest_expiry():
    from optbt.signals.surface import interp
    T, v = np.array([20.0, 50.0]), np.array([0.2, 0.3])
    assert np.isnan(interp(T, v, 91))                       # nothing at or beyond 91 days
    assert interp(np.array([120.0]), np.array([0.25]), 91) == 0.25   # only longer: flat from the nearest
    assert interp(np.array([60.0, 120.0]), np.array([0.2, 0.3]), 90) == pytest.approx(0.25)


def test_term_is_sane(feats):
    assert feats.term.between(0.3, 3.0).mean() > 0.99
