"""Exact Greek P&L attribution by full revaluation (a waterfall), valid down to expiry.

For one option, with V(S, sigma, T) Black-Scholes and Greeks at t0:
  delta = Delta0 dS
  gamma = V(S1,s0,T0) - V(S0,s0,T0) - Delta0 dS                  (all higher spot orders)
  vega  = Vega0 dsigma
  volga = V(S0,s1,T0) - V(S0,s0,T0) - Vega0 dsigma               (all higher vol orders)
  vanna = V(S1,s1,T0) - V(S1,s0,T0) - V(S0,s1,T0) + V(S0,s0,T0)  (exact spot-vol cross)
  theta = V(S1,s1,T1) - V(S1,s1,T0)                              (time, incl. charm/colour at the new spot and vol)
The six add up to V(S1,s1,T1) - V(S0,s0,T0); residual = actual - that (model vs market marks, rate/dividend changes).
At expiry V(., ., 0) is intrinsic."""
from __future__ import annotations

import numpy as np

from optbt.pricing.bs import bs_greeks, bs_price

BUCKETS = ("delta", "gamma", "vega", "vanna", "volga", "theta")


def value(S, K, T, s, r, q, ty):
    S, K, T, s, ty = (np.atleast_1d(x) for x in np.broadcast_arrays(
        np.asarray(S, float), np.asarray(K, float), np.asarray(T, float), np.asarray(s, float), np.asarray(ty)))
    out = np.where(ty == "C", np.maximum(S - K, 0.0), np.maximum(K - S, 0.0))
    live = T > 1e-6
    if live.any():
        out[live] = bs_price(S[live], K[live], T[live], s[live], r, q, ty[live])
    return out


def waterfall(S0, S1, s0, s1, K, T0, T1, r, q, ty) -> dict[str, np.ndarray]:
    """Per-option buckets (per unit, per share). Arrays broadcast; T in years."""
    g = bs_greeks(S0, K, T0, s0, r, q, ty)
    v00 = value(S0, K, T0, s0, r, q, ty)
    v10 = value(S1, K, T0, s0, r, q, ty)
    v01 = value(S0, K, T0, s1, r, q, ty)
    v11 = value(S1, K, T0, s1, r, q, ty)
    end = value(S1, K, T1, s1, r, q, ty)
    dS, ds = np.asarray(S1, float) - S0, np.asarray(s1, float) - s0
    return dict(delta=g["delta"] * dS, gamma=v10 - v00 - g["delta"] * dS, vega=g["vega"] * ds,
                volga=v01 - v00 - g["vega"] * ds, vanna=v11 - v10 - v01 + v00, theta=end - v11, model=end - v00)
