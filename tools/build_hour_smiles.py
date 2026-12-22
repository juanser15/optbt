"""Fit a forward and a smile to every (day, hour, expiry) of the hourly option trade bars.

Model: iv(x) = a + b x + (cl if x < 0 else cr) x^2, x = ln(K/F)/sqrt(T), T in years of trading time. The last trades of an hour are not
simultaneous, so single prices are off by delta x (spot move since that trade). Writing iv_i(F0) = iv(x_i) + (delta_i/vega_i) dF makes the
forward shift linear too: smile and forward come out of one weighted, robust least squares (4 passes). Out-of-the-money options only plus
the strikes nearest the money; weight = sqrt(volume), capped. Kept only with >= 8 strikes, both sides of the forward, and a sane fit.
Usage: python build_hour_smiles.py BARS_DIR OUT_DIR ROOT MARKET_DIR [MAX_DTE=45] [FROM_MONTH]"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from optbt.pricing.bs import bs_greeks, implied_vol
from optbt.structures.sources import years_left

bars, out, root, market = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4])
MAXD = int(sys.argv[5]) if len(sys.argv) > 5 else 45


def parity(g, near=None):
    c, p = g[g["type"] == "C"].set_index("strike"), g[g["type"] == "P"].set_index("strike")
    k = c.index.intersection(p.index)
    if len(k) == 0:
        return np.nan
    d = c.px[k] - p.px[k]
    F = d + k.to_numpy()
    o = d.abs().sort_values().index[:5]
    return float(np.median(F[o]))


def fit(g, F, T):
    K, px, ty = g.strike.to_numpy(float), g.px.to_numpy(float), g["type"].to_numpy()
    w0 = np.sqrt(np.minimum(g.volume.to_numpy(float), 400))
    p = None
    for it in range(5):
        x = np.log(K / F) / np.sqrt(T)
        iv = implied_vol(px, F, K, T, 0.0, 0.0, ty)
        ok = np.isfinite(iv) & (iv > 0.02) & (iv < 3)
        if ok.sum() < 8:
            return None
        s = np.median(iv[ok & (np.abs(x) < np.nanmedian(np.abs(x[ok])) + 1e-12)])
        otm = np.where(ty == "C", x > -0.35 * s, x < 0.35 * s) & (np.abs(x) < 4.5 * s)
        ok &= otm
        if ok.sum() < 8 or (x[ok] < 0).sum() < 3 or (x[ok] > 0).sum() < 3:
            return None
        gr = bs_greeks(F, K[ok], T, iv[ok], 0.0, 0.0, ty[ok])
        X, y, vega = x[ok], iv[ok], np.maximum(gr["vega"], 1e-6)
        r_ = gr["delta"] / vega
        A = np.c_[np.ones(len(X)), X, np.where(X < 0, X * X, 0), np.where(X >= 0, X * X, 0), r_]
        # noise of one print in vol units: tick + asynchronous spot, both divided by vega
        sd = (0.05 + 0.02 * px[ok] + np.abs(gr["delta"]) * 0.0004 * F) / vega + 0.002
        w = w0[ok] / sd
        rob = np.ones(len(X))
        for _ in range(4):
            W = w * rob
            lam = np.diag([0, 0, 1e-6, 1e-6, 1e-9]) * (W ** 2).sum()
            try:
                b = np.linalg.solve(A.T @ (A * (W ** 2)[:, None]) + lam, A.T @ (y * W ** 2))
            except np.linalg.LinAlgError:
                return None
            z = np.abs(y - A @ b) / sd
            z /= max(np.median(z) * 1.4826, 0.25)
            rob = np.sqrt(np.where(z < 1.5, 1, 1.5 / np.maximum(z, 1e-9)) * (z < 6))
        dF = float(np.clip(b[4], -0.01 * F, 0.01 * F))
        F += dF                                   # iv(F0) = iv(F true) + delta/vega (F true - F0) at a fixed price
        p = b
        if abs(dF) < 1e-3 * np.sqrt(F):
            break
    a, bb, cl, cr = p[:4]
    if not 0.02 < a < 2.5:
        return None
    res = (y - A @ p) * vega
    use = rob > 0.3
    return dict(F=F, a=a, b=bb, cl=cl, cr=cr, xlo=float(X[use].min()), xhi=float(X[use].max()), klo=float(K[ok][use].min()), khi=float(K[ok][use].max()),
                n=int(use.sum()), err=float(np.sqrt(np.average(res[use] ** 2, weights=w0[ok][use]))))


def month(f):
    x = pd.read_parquet(f)
    x = x[(x.root == root) & x.m.between(30, 390)]
    x = x[(x.expiry - x.day).dt.days <= MAXD]
    x["px"] = x.close
    rows = []
    for day, d in x.groupby("day"):
        end = 210 if (d.m.max() <= 270 and d.groupby("m").volume.sum().get(270, 0) < 0.05 * d.volume.sum()) else 390
        d = d[d.m <= end]
        lastF = {}
        for (m, e), g in d.groupby(["m", "expiry"]):
            T = float(years_left(day, end, m, e))
            if T <= 0:
                T = 2 / 98280.0            # last prints of an expiring option: about two minutes left
            F0 = parity(g)
            if not np.isfinite(F0):
                F0 = lastF.get(m, np.nan)
            if not np.isfinite(F0):
                continue
            with np.errstate(all="ignore"):
                r = fit(g, F0, T)
            if r is None or abs(r["F"] / F0 - 1) > 0.02:
                continue
            lastF[m] = r["F"]
            rows.append(dict(day=day, m=int(m), expiry=e, end=end, **r))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    fs = sorted(bars.glob("h_*.parquet"))
    if len(sys.argv) > 6:
        fs = [f for f in fs if f.stem[2:] >= sys.argv[6]]
    with ProcessPoolExecutor(2) as ex:
        L = []
        for i, r in enumerate(ex.map(month, fs)):
            L.append(r); print(fs[i].stem, len(r), flush=True)
    out.mkdir(parents=True, exist_ok=True)
    z = pd.concat(L, ignore_index=True)
    z.to_parquet(out / f"smile_{root}.parquet", index=False)
    print(len(z), z.day.nunique(), "days", z.err.describe().round(3).to_dict())
