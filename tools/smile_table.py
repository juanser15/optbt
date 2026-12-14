"""Daily quadratic smiles (a, b, c in log-forward-moneyness) for a set of expiries, from the chain store.

python tools/smile_table.py --store store --runs runs/web/A runs/web/B --out runs/web/smiles-v1.parquet
Expiries come from the runs' ledgers. Quotes used: out of the money (puts K<F, calls K>=F), bid > 0, mid >= 0.05,
|k| within [-6, +3] x sigma_atm sqrt(T), at least 6 quotes with 2 on each side; vega-weighted fit."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from optbt.data.market import MarketData  # noqa: E402
from optbt.metrics.smile import fit_smile  # noqa: E402
from optbt.pricing.bs import bs_greeks, implied_vol  # noqa: E402


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--store", default="store")
    p.add_argument("--und", default="SPY")
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    exps = set()
    for r in a.runs:
        L = pd.read_parquet(Path(r) / "ledger.parquet")
        exps |= set(L.expiry.astype(str).str[:10])
    mk = MarketData(a.store, "daily", a.und)
    rows = []
    for f in sorted((Path(a.store) / f"underlying={a.und}" / "clock=daily").glob("year=*/part.parquet")):
        d = pd.read_parquet(f, columns=["ts", "expiry", "type", "strike", "bid", "ask"])
        d["expiry"] = d.expiry.astype(str).str[:10]
        d = d[d.expiry.isin(exps)]
        if d.empty:
            continue
        for c in ("strike", "bid", "ask"):
            d[c] = d[c].astype(float)
        d["mid"] = (d.bid + d.ask) / 2
        for ts, g in d.groupby("ts"):
            S, r, q = mk.spot(ts), mk.rate(ts), mk.qyield(ts)
            for e, h in g.groupby("expiry"):
                T = ((pd.Timestamp(e) + pd.Timedelta(hours=16)) - ts).total_seconds() / (365 * 86400)
                if T < 3 / 365:
                    continue
                F = S * np.exp((r - q) * T)
                otm = ((h.type == "P") & (h.strike < F)) | ((h.type == "C") & (h.strike >= F))
                h = h[otm & (h.bid > 0) & (h.mid >= 0.05)]
                if len(h) < 6:
                    continue
                K, ty, mid = h.strike.values, h.type.values, h.mid.values
                iv = implied_vol(mid, S, K, T, r, q, ty)
                k = np.log(K / F)
                ok = np.isfinite(iv) & (iv > 0.01) & (iv < 3)
                if ok.sum() < 6:
                    continue
                atm = float(np.interp(0.0, np.sort(k[ok]), iv[ok][np.argsort(k[ok])]))
                sd = atm * np.sqrt(T)
                ok &= (k >= -6 * sd) & (k <= 3 * sd)
                if ok.sum() < 6 or (k[ok] < 0).sum() < 2 or (k[ok] >= 0).sum() < 2:
                    continue
                w = bs_greeks(S, K[ok], T, iv[ok], r, q, ty[ok])["vega"]
                A, B, C, rmse = fit_smile(k[ok], iv[ok], w)
                o = np.argsort(k[ok])
                rows.append(dict(ts=ts, expiry=e, T=T, S=S, F=F, a=A, b=B, c=C, rmse=rmse, n=int(ok.sum()), sd=sd,
                                 kp=k[ok][o].round(6).tolist(), ivp=iv[ok][o].round(6).tolist(),
                                 kmin=float(k[ok].min()), kmax=float(k[ok].max())))
        print(f.parent.name, len(rows), flush=True)
    out = pd.DataFrame(rows)
    out.to_parquet(a.out)
    print(a.out, len(out))


if __name__ == "__main__":
    main()
