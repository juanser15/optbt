import numpy as np

from optbt.metrics.attribution import BUCKETS, value, waterfall
from optbt.pricing.bs import bs_price


def test_buckets_add_up_to_repricing_exactly():
    S0, S1, s0, s1 = 300.0, 270.0, 0.15, 0.40
    K = np.array([320.0, 280.0, 340.0]); ty = np.array(["P", "P", "C"])
    w = waterfall(S0, S1, s0, s1, K, 30 / 365, 29 / 365, 0.01, 0.015, ty)
    want = bs_price(S1, K, 29 / 365, s1, 0.01, 0.015, ty) - bs_price(S0, K, 30 / 365, s0, 0.01, 0.015, ty)
    assert np.allclose(sum(w[b] for b in BUCKETS), want, atol=1e-10)
    assert np.allclose(w["model"], want, atol=1e-10)


def test_small_moves_match_taylor_cross_term():
    from optbt.pricing.bs import bs_greeks
    S0, s0, K, T = 100.0, 0.2, 105.0, 0.25
    w = waterfall(S0, S0 + 0.01, s0, s0 + 1e-4, K, T, T, 0.0, 0.0, "C")
    g = bs_greeks(S0, K, T, s0, 0.0, 0.0, "C")
    assert np.isclose(w["vanna"], g["vanna"] * 0.01 * 1e-4, rtol=1e-3)
    assert np.isclose(w["volga"], 0.5 * g["volga"] * 1e-8, rtol=1e-2)


def test_expiry_values_at_intrinsic():
    w = waterfall(330.0, 230.0, 0.2, 0.2, np.array([329.0]), 1 / 365, 0.0, 0.0, 0.0, np.array(["P"]))
    assert np.isclose(w["model"][0], 99.0 - value(330.0, 329.0, 1 / 365, 0.2, 0.0, 0.0, "P")[0])
