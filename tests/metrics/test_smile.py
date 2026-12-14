import numpy as np

from optbt.metrics.smile import SMILE_PARTS, fit_smile, smile, split_dsigma


def test_fit_recovers_a_quadratic_smile():
    k = np.linspace(-0.3, 0.1, 25)
    a, b, c, rmse = fit_smile(k, smile(0.18, -0.9, 1.5, k), np.ones_like(k))
    assert np.allclose([a, b, c], [0.18, -0.9, 1.5]) and rmse < 1e-12


def test_split_adds_up_and_attributes_pure_moves():
    k0 = np.array([-0.2, -0.05, 0.03]); dS = -0.05
    k1 = k0 - np.log(1 + dS)                     # same strikes after a 5% fall: closer to / further from the money
    p0, p1 = (0.20, -1.0, 2.0), (0.25, -1.3, 2.0)
    s0, s1 = smile(*p0, k0), smile(*p1, k1)
    parts = split_dsigma(s1 - s0, k0, k1, p0, p1)
    assert np.allclose(sum(parts[n] for n in SMILE_PARTS), s1 - s0)
    assert np.allclose(parts["level"], 0.05) and np.allclose(parts["skew"], -0.3 * k0)
    assert np.allclose(parts["curv"], 0) and np.allclose(parts["resid"], 0)
    assert np.allclose(parts["roll"], smile(*p1, k1) - smile(*p1, k0))


def test_constant_maturity_interpolates_in_T():
    import pandas as pd
    from optbt.metrics.smile import constant_maturity
    t = pd.Timestamp("2020-01-02")
    tab = pd.DataFrame(dict(ts=[t, t], T=[20 / 365, 40 / 365], a=[0.1, 0.2], b=[-1.0, -0.5], c=[0.0, 1.0]))
    cm = constant_maturity(tab, 30)
    assert np.allclose(cm.loc[t].values, [0.15, -0.75, 0.5])


def test_spot_vol_beta_recovers_slope_and_is_point_in_time():
    import pandas as pd
    from optbt.metrics.smile import spot_vol_beta
    rng = np.random.default_rng(0)
    x = rng.normal(0, 0.01, 300)
    idx = pd.bdate_range("2020-01-01", periods=301)
    spot = pd.Series(100 * np.exp(np.concatenate([[0], np.cumsum(x)])), index=idx)
    atm = pd.Series(0.2 + np.concatenate([[0], np.cumsum(-1.5 * x)]), index=idx)
    b = spot_vol_beta(atm, spot)
    assert np.isclose(b.iloc[-1], -1.5, atol=1e-6)
    atm2 = atm.copy(); atm2.iloc[200:] += np.linspace(0, 1, 101)
    assert np.allclose(spot_vol_beta(atm2, spot).iloc[:200], b.iloc[:200], equal_nan=True)  # future does not leak


def test_curve_split_adds_up_and_is_exact_on_observed_strikes():
    from optbt.metrics.smile import CURVE_PARTS, curve, split_dsigma_curve
    k = np.linspace(-0.4, 0.15, 56)
    f0 = curve(k, smile(0.20, -1.0, 2.0, k))
    f1 = curve(k, smile(0.30, -0.7, 1.0, k))
    K0 = np.array([-0.2, -0.1]); K1 = K0 + 0.05     # spot fell ~5%: strikes closer to the money
    ds = f1(K1) - f0(K0)
    p = split_dsigma_curve(ds, K0, K1, f0, f1, -1.0, -0.7)
    assert np.allclose(sum(p[n] for n in CURVE_PARTS if n in p), ds)
    assert np.allclose(p["resid"], 0, atol=1e-12) and np.allclose(p["level"], f1(0) - f0(0))
    assert np.allclose(p["slope"], 0.3 * K0)
