"""Second pass over the hourly trades: the four-parameter smile of build_hour_smiles.py is too stiff near the money for same-day options (it overprices the 2025-26
afternoon straddle by 5 to 15%), although the trades themselves sit within 0.05 of the quotes. Here the residuals of the trades around that smile are smoothed
strike by strike (Gaussian kernel, weight = sqrt(volume) / noise^2, pulled to zero where little trades) and stored as implied vol per strike.
Usage: python build_hour_knots.py BARS_DIR STORE_DIR ROOT FROM_MONTH [MAX_DTE=45]  -> STORE_DIR/knots_<ROOT>.parquet (day, m, expiry, strike, iv)"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from optbt.pricing.bs import bs_greeks, implied_vol
from optbt.structures.sources import smile_iv, years_left

bars, store, root, frm = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], sys.argv[4]
MAXD = int(sys.argv[5]) if len(sys.argv) > 5 else 45
P = pd.read_parquet(store / f"smile_{root}.parquet")
P = P[((P.expiry - P.day).dt.days <= MAXD) & (P.day >= pd.Timestamp(frm))]
out = []
for f in sorted(bars.glob("h_*.parquet")):
    if f.stem[2:] < frm:
        continue
    x = pd.read_parquet(f, columns=["day", "m", "root", "expiry", "type", "strike", "close", "volume"])
    x = x[x.root == root].drop(columns="root").merge(P, on=["day", "m", "expiry"], validate="many_to_one")
    left = {k: float(years_left(k[0], k[3], k[1], k[2])) for k in x[["day", "m", "expiry", "end"]].drop_duplicates().itertuples(index=False, name=None)}
    x["T"] = [left[k] for k in zip(x.day, x.m, x.expiry, x.end)]
    x = x[x["T"] > 1e-6]
    K, F, T, px = (x[c].to_numpy(float) for c in ("strike", "F", "T", "close"))
    ty = x["type"].to_numpy()
    z = np.log(K / F) / np.sqrt(T)
    base = np.maximum(x.a + x.b * np.clip(z, x.xlo, x.xhi) + np.where(z < 0, x.cl, x.cr) * np.clip(z, x.xlo, x.xhi) ** 2, 0.02).to_numpy()
    near = np.abs(K - F) <= 0.0012 * F
    use = (np.where(ty == "C", K >= F, K <= F) | near) & (z >= x.xlo) & (z <= x.xhi)
    x, K, F, T, px, ty, base = x[use], K[use], F[use], T[use], px[use], ty[use], base[use]
    iv = implied_vol(px, F, K, T, 0.0, 0.0, ty, iters=45)
    g = bs_greeks(F, K, T, base, 0.0, 0.0, ty)
    sd = (0.03 + 0.01 * px + np.abs(g["delta"]) * 0.00006 * F) / np.maximum(g["vega"], 1e-6) + 0.001
    r = iv - base
    ok = np.isfinite(r) & (np.abs(r) < 0.5 * base)
    d = pd.DataFrame(dict(day=x.day, m=x.m, expiry=x.expiry, strike=K, r=r, w=np.sqrt(np.minimum(x.volume.to_numpy(float), 400)) / sd ** 2, base=base, sd=sd))[ok]
    for k, q in d.groupby(["day", "m", "expiry"], sort=False):
        s = np.unique(q.strike.to_numpy())
        if len(s) < 6:
            continue
        kk, w, rr = q.strike.to_numpy(), q.w.to_numpy(), q.r.to_numpy()
        h = max(5.0, np.median(np.diff(s))) * 1.0
        G = np.exp(-0.5 * ((s[:, None] - kk) / h) ** 2) * w
        est = (G @ rr) / (G.sum(1) + 0.15 * np.median(w))
        b = q.groupby("strike").base.first().reindex(s).to_numpy()
        out.append(pd.DataFrame(dict(day=k[0], m=np.int16(k[1]), expiry=k[2], strike=s.astype("float32"), iv=(b + est).astype("float32"))))
    print(f.stem, len(d), flush=True)
o = pd.concat(out, ignore_index=True)
o.to_parquet(store / f"knots_{root}.parquet", index=False, compression="zstd", compression_level=12)
print(len(o), o.day.nunique(), "days")
