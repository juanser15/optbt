import numpy as np
import pandas as pd

from optbt.signals.ranks import tercile, trailing_rank


def legacy_prank(s, n=504, mn=252):
    v = s.values
    out = np.full(len(v), np.nan)
    for i in range(len(v)):
        w = v[max(0, i - n):i]
        w = w[np.isfinite(w)]
        if len(w) >= mn and np.isfinite(v[i]):
            out[i] = (w < v[i]).mean()
    return pd.Series(out, index=s.index)


def test_equals_legacy_ranks(spyth_root):
    F = pd.read_parquet(spyth_root / "sg_features.parquet")
    for k in ("wing_cost", "put_skew", "call_skew", "term"):
        a, b = trailing_rank(F[k]).to_numpy(), F[k + "_rk"].to_numpy()
        assert (np.isnan(a) == np.isnan(b)).all() and np.array_equal(a[~np.isnan(a)], b[~np.isnan(b)]), k


def test_short_history_gives_nan_and_middle_tercile():
    s = pd.Series(np.r_[np.arange(300.0), [np.nan] * 5])
    r = trailing_rank(s)
    assert r.iloc[:252].isna().all() and r.iloc[252] == 1.0 and r.iloc[-1] != r.iloc[-1]
    assert tercile(np.nan) == 1 and tercile(None) == 1 and tercile(0.1) == 0 and tercile(0.9) == 2 and tercile(0.5) == 1


def test_matches_reference_on_random_gaps():
    rng = np.random.default_rng(0)
    s = pd.Series(rng.normal(size=900))
    s[rng.random(900) < 0.1] = np.nan
    assert np.allclose(trailing_rank(s), legacy_prank(s), equal_nan=True, atol=0, rtol=0)
