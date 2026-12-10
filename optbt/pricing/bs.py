"""Black-Scholes-Merton with continuous dividend yield. Units: T in years, sigma/r/q as decimals, prices per share.
vega per 1.00 of vol, theta and charm per calendar day (/365), same conventions as the 2026-12-10 studies."""
from __future__ import annotations

import numpy as np
from scipy.special import ndtr

_SQ2PI = np.sqrt(2.0 * np.pi)


def _npdf(x):
    return np.exp(-0.5 * x * x) / _SQ2PI


def _d12(S, K, T, sigma, r, q):
    T = np.maximum(np.asarray(T, dtype=float), 1e-6)
    s = np.maximum(np.asarray(sigma, dtype=float), 1e-4)
    sq = np.sqrt(T)
    d1 = (np.log(np.asarray(S, float) / np.asarray(K, float)) + (r - q + 0.5 * s * s) * T) / (s * sq)
    return d1, d1 - s * sq, T, s, sq


def bs_price(S, K, T, sigma, r, q, type) -> np.ndarray:
    d1, d2, T, s, sq = _d12(S, K, T, sigma, r, q)
    S, K = np.asarray(S, float), np.asarray(K, float)
    call = S * np.exp(-q * T) * ndtr(d1) - K * np.exp(-r * T) * ndtr(d2)
    put = K * np.exp(-r * T) * ndtr(-d2) - S * np.exp(-q * T) * ndtr(-d1)
    return np.where(np.asarray(type) == "C", call, put)


def bs_greeks(S, K, T, sigma, r, q, type) -> dict[str, np.ndarray]:
    d1, d2, T, s, sq = _d12(S, K, T, sigma, r, q)
    S, K = np.asarray(S, float), np.asarray(K, float)
    call = np.asarray(type) == "C"
    nd, eq, er = _npdf(d1), np.exp(-q * T), np.exp(-r * T)
    delta = np.where(call, eq * ndtr(d1), -eq * ndtr(-d1))
    gamma = eq * nd / (S * s * sq)
    vega = S * eq * nd * sq
    theta_c = -S * eq * nd * s / (2 * sq) - r * K * er * ndtr(d2) + q * S * eq * ndtr(d1)
    theta_p = -S * eq * nd * s / (2 * sq) + r * K * er * ndtr(-d2) - q * S * eq * ndtr(-d1)
    core = eq * nd * (2 * (r - q) * T - d2 * s * sq) / (2 * T * s * sq)
    charm = np.where(call, q * eq * ndtr(d1) - core, -q * eq * ndtr(-d1) - core) / 365.0
    return dict(delta=delta, gamma=gamma, vega=vega, theta=np.where(call, theta_c, theta_p) / 365.0,
                vanna=-eq * nd * d2 / s, volga=vega * d1 * d2 / s, charm=charm,
                speed=-gamma / S * (d1 / (s * sq) + 1), zomma=gamma * (d1 * d2 - 1) / s)


def minvar_delta(delta_bs, vega, S, skew, skew_beta: float = 1.5) -> np.ndarray:
    """Minimum-variance delta (Sepp): delta + (skew_beta - 1) * skew * vega / S."""
    return np.asarray(delta_bs, float) + (skew_beta - 1.0) * np.asarray(skew, float) * np.asarray(vega, float) / S


def implied_vol(price, S, K, T, r, q, type, lo: float = 1e-4, hi: float = 5.0, iters: int = 100) -> np.ndarray:
    """Black-Scholes implied vol by vectorized bisection; NaN where the price is outside the no-arbitrage range."""
    price, K = np.asarray(price, float), np.asarray(K, float)
    a, b = np.full(price.shape, lo), np.full(price.shape, hi)
    pa, pb = bs_price(S, K, T, a, r, q, type), bs_price(S, K, T, b, r, q, type)
    bad = ~((price > pa) & (price < pb))
    for _ in range(iters):
        m = 0.5 * (a + b)
        pm = bs_price(S, K, T, m, r, q, type)
        up = pm < price
        a, b = np.where(up, m, a), np.where(up, b, m)
    out = 0.5 * (a + b)
    out[bad] = np.nan
    return out
