"""Daily smile per expiry and the split of a strike's implied-vol change into smile moves.

Smile model, in log-moneyness k = ln(K / F) with F = S e^{(r-q)T}:
    sigma(k) = a + b k + c k^2      (a: ATM-forward vol, b: slope/skew, c: curvature)
fitted by vega-weighted least squares on out-of-the-money quotes (puts below F, calls at/above F).

For a strike K held from t0 to t1 (k0 = ln K/F0, k1 = ln K/F1) its actual change dsigma = s1 - s0 is split into
    roll  = sig1(k1) - sig1(k0)          the strike slides along today's smile because the forward moved
    level = a1 - a0                       ATM vol change at fixed moneyness
    skew  = (b1 - b0) k0                  slope change, felt in proportion to the strike's moneyness
    curv  = (c1 - c0) k0^2                curvature change
    resid = dsigma - (roll + level + skew + curv)   strike-specific move, and the change in fit error
which add up to dsigma exactly."""
from __future__ import annotations

import numpy as np

SMILE_PARTS = ("roll", "level", "skew", "curv", "resid")


def fit_smile(k, iv, w) -> tuple[float, float, float, float]:
    """Weighted least squares of iv on (1, k, k^2). Returns a, b, c and the weighted RMSE."""
    k, iv, w = (np.asarray(x, float) for x in (k, iv, w))
    X = np.column_stack([np.ones_like(k), k, k * k])
    sw = np.sqrt(w)
    beta, *_ = np.linalg.lstsq(X * sw[:, None], iv * sw, rcond=None)
    res = iv - X @ beta
    return float(beta[0]), float(beta[1]), float(beta[2]), float(np.sqrt(np.sum(w * res ** 2) / np.sum(w)))


def smile(a, b, c, k):
    return a + b * k + c * np.asarray(k) ** 2


def split_dsigma_curve(dsigma, k0, k1, f0, f1, b0, b1) -> dict[str, np.ndarray]:
    """Split with the observed smile curves f0, f1 (callables of k, e.g. interpolated OTM implied vols):
        roll  = f1(k1) - f1(k0)                                   slide along today's smile as the forward moves
        level = f1(0) - f0(0)                                     ATM-forward vol change
        slope = (b1 - b0) k0                                      part of the shape change explained by the fitted slope
        shape = [f1(k0) - f1(0)] - [f0(k0) - f0(0)] - slope       rest of the change of the smile at this moneyness
        resid = dsigma - (roll + level + slope + shape)            the strike's own vol vs the curve (fit/quote noise)
    """
    k0, k1 = np.asarray(k0, float), np.asarray(k1, float)
    a0, a1 = f0(0.0), f1(0.0)
    out = dict(roll=f1(k1) - f1(k0), level=np.full_like(k0, a1 - a0), slope=(b1 - b0) * k0)
    out["shape"] = (f1(k0) - a1) - (f0(k0) - a0) - out["slope"]
    out["resid"] = np.asarray(dsigma, float) - sum(out[n] for n in ("roll", "level", "slope", "shape"))
    return out


CURVE_PARTS = ("roll", "level", "slope", "shape", "resid", "outside")


def curve(kpts, ivpts):
    """Piecewise-linear smile in k through the observed points, flat beyond them."""
    kp, ip = np.asarray(kpts, float), np.asarray(ivpts, float)
    return lambda k: np.interp(k, kp, ip)


def split_dsigma(dsigma, k0, k1, p0, p1) -> dict[str, np.ndarray]:
    """p0, p1 = (a, b, c) of the expiry's smile at t0 and t1."""
    a0, b0, c0 = p0
    a1, b1, c1 = p1
    k0, k1 = np.asarray(k0, float), np.asarray(k1, float)
    out = dict(roll=smile(a1, b1, c1, k1) - smile(a1, b1, c1, k0), level=np.full_like(k0, a1 - a0),
               skew=(b1 - b0) * k0, curv=(c1 - c0) * k0 ** 2)
    out["resid"] = np.asarray(dsigma, float) - sum(out[n] for n in ("roll", "level", "skew", "curv"))
    return out


def constant_maturity(table, days: float = 30.0):
    """Per day, a, b, c interpolated linearly in T between the two expiries that bracket `days` (else the nearest).
    `table` has columns ts, T, a, b, c (one row per ts and expiry)."""
    import pandas as pd
    t = days / 365.0
    out = {}
    for ts, g in table.groupby("ts"):
        g = g.sort_values("T")
        lo, hi = g[g["T"] <= t], g[g["T"] > t]
        if len(lo) and len(hi):
            x0, x1 = lo.iloc[-1], hi.iloc[0]
            u = (t - x0["T"]) / (x1["T"] - x0["T"])
            out[ts] = [(1 - u) * x0[c] + u * x1[c] for c in ("a", "b", "c")]
        else:
            x = g.iloc[(g["T"] - t).abs().argmin()]
            out[ts] = [x["a"], x["b"], x["c"]]
    return pd.DataFrame.from_dict(out, orient="index", columns=["a", "b", "c"]).sort_index()


def spot_vol_beta(atm, spot, window: int = 60, min_obs: int = 40):
    """Rolling OLS slope of the daily ATM-vol change on the daily log-return, using data up to and including each
    day (point in time). Units: vol (decimal) per unit log-return; beta/100 is vol points per 1% move."""
    import pandas as pd
    d = pd.DataFrame({"dv": atm.diff(), "x": np.log(spot).diff()}).dropna()
    cov = d.dv.rolling(window, min_periods=min_obs).cov(d.x)
    var = d.x.rolling(window, min_periods=min_obs).var()
    return (cov / var).reindex(atm.index)
