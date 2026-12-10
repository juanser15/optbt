import numpy as np
import pandas as pd

from optbt.research.bootstrap import block_bootstrap_diff


def _ar(n, phi, rng, mu):
    e = rng.normal(scale=0.01, size=n)
    x = np.empty(n)
    x[0] = e[0]
    for t in range(1, n):
        x[t] = phi * x[t - 1] + e[t]
    return pd.Series(x + mu, index=pd.bdate_range("2015-01-01", periods=n))


def test_reproducible_and_identical_series():
    rng = np.random.default_rng(1)
    a, b = _ar(500, 0.3, rng, 0.001), _ar(500, 0.3, rng, 0.0)
    r1 = block_bootstrap_diff(a, b, np.mean, n=300, seed=7)
    r2 = block_bootstrap_diff(a, b, np.mean, n=300, seed=7)
    assert r1 == r2 and r1["lo"] <= r1["point"] <= r1["hi"] and r1["n_days"] == 500
    z = block_bootstrap_diff(a, a, np.mean, n=200, seed=1)
    assert z["lo"] == z["hi"] == z["point"] == 0.0


def test_ci_coverage_on_autocorrelated_data():
    rng = np.random.default_rng(42)
    cover = 0
    for _ in range(50):
        a, b = _ar(600, 0.5, rng, 0.0005), _ar(600, 0.5, rng, 0.0)
        r = block_bootstrap_diff(a, b, np.mean, block=21, n=400, seed=int(rng.integers(1e9)))
        cover += r["lo"] <= 0.0005 <= r["hi"]
    assert cover >= 45


def test_pairs_on_common_days():
    a = pd.Series(1.0, index=pd.bdate_range("2020-01-01", periods=100))
    b = pd.Series(0.0, index=pd.bdate_range("2020-02-01", periods=100))
    r = block_bootstrap_diff(a, b, np.mean, n=50)
    assert r["n_days"] == len(a.index.intersection(b.index)) and r["point"] == 1.0
