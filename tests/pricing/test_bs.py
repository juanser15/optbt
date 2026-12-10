import numpy as np
import pytest

from optbt.engine.costs import option_cost, stock_cost
from optbt.pricing.bs import bs_greeks, bs_price, minvar_delta
from optbt.spec.strategy import Costs

S, K, T, V, R, Q = 400.0, np.array([340.0, 400.0, 460.0]), 0.25, np.array([0.30, 0.20, 0.16]), 0.04, 0.015


def test_put_call_parity():
    c, p = bs_price(S, K, T, V, R, Q, "C"), bs_price(S, K, T, V, R, Q, "P")
    assert np.allclose(c - p, S * np.exp(-Q * T) - K * np.exp(-R * T), atol=1e-10, rtol=0)


def test_known_value():
    # Hull-style check: S=K=100, T=1, vol 20%, r=5%, q=0 -> call 10.4506
    assert abs(float(bs_price(100.0, 100.0, 1.0, 0.2, 0.05, 0.0, "C")) - 10.450583572185565) < 1e-10


@pytest.mark.parametrize("cp", ["C", "P"])
def test_greeks_vs_finite_difference(cp):
    g = bs_greeks(S, K, T, V, R, Q, cp)
    f = lambda s=S, t=T, v=V: bs_price(s, K, t, v, R, Q, cp)  # noqa: E731
    hs, hv, ht = 1e-2, 1e-4, 1e-5
    num = {
        "delta": (f(s=S + hs) - f(s=S - hs)) / (2 * hs),
        "gamma": (f(s=S + hs) - 2 * f() + f(s=S - hs)) / hs**2,
        "vega": (f(v=V + hv) - f(v=V - hv)) / (2 * hv),
        "theta": -(f(t=T + ht) - f(t=T - ht)) / (2 * ht) / 365.0,
    }
    dS = lambda key, h=hs: (bs_greeks(S + h, K, T, V, R, Q, cp)[key] - bs_greeks(S - h, K, T, V, R, Q, cp)[key]) / (2 * h)  # noqa: E731
    dV = lambda key, h=hv: (bs_greeks(S, K, T, V + h, R, Q, cp)[key] - bs_greeks(S, K, T, V - h, R, Q, cp)[key]) / (2 * h)  # noqa: E731
    num["vanna"] = dV("delta")
    num["volga"] = dV("vega")
    num["speed"] = dS("gamma")
    num["zomma"] = dV("gamma")
    num["charm"] = -(bs_greeks(S, K, T + ht, V, R, Q, cp)["delta"] - bs_greeks(S, K, T - ht, V, R, Q, cp)["delta"]) / (2 * ht) / 365.0
    for k, v in num.items():
        assert np.allclose(g[k], v, rtol=1e-4, atol=1e-9), k


def test_minvar_delta():
    assert np.isclose(minvar_delta(-0.10, 50.0, 400.0, -0.8), -0.10 + 0.5 * -0.8 * 50.0 / 400.0)


def test_option_cost_example():
    assert option_cost(2, 0.04, Costs()) == pytest.approx(3.30, abs=1e-12)
    assert option_cost(-2, np.nan, Costs()) == pytest.approx(1.30, abs=1e-12)  # unknown spread: commission only


def test_stock_cost():
    assert stock_cost(-100, 0.02, Costs()) == pytest.approx(100 * (0.01 + 0.0035), abs=1e-12)
    assert stock_cost(100, 0.02, Costs(stock_half_spread=False)) == pytest.approx(0.35, abs=1e-12)


def test_implied_vol_roundtrip():
    from optbt.pricing.bs import implied_vol
    vols = np.array([0.12, 0.2, 0.35, 0.8])
    K = np.array([380.0, 400.0, 420.0, 300.0])
    for cp in ("C", "P"):
        px = bs_price(S, K, T, vols, R, Q, cp)
        assert np.allclose(implied_vol(px, S, K, T, R, Q, cp), vols, atol=1e-8)
    assert np.isnan(implied_vol(np.array([0.0]), S, np.array([400.0]), T, R, Q, "C"))[0]  # below intrinsic/zero
