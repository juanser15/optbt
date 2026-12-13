"""Daily Greek P&L attribution of a saved run (ledger + chain store), and the book's Greeks at each entry.

Per leg, close-to-close, Greeks at t0, per-strike vendor IV (implied from mid where the vendor IV is missing):
dV = delta dS + 1/2 gamma dS^2 + vega dsig + vanna dS dsig + 1/2 volga dsig^2 + theta dt + residual.
Positions scale by qty * multiplier. Writes attribution and entry Greeks as parquet.

python tools/greek_attribution.py runs/<run> --store store --out runs/<run>/attrib-v1
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from optbt.data.market import MarketData  # noqa: E402
from optbt.pricing.bs import bs_greeks, implied_vol  # noqa: E402

KEY = ["expiry", "type", "strike"]


def books(ledger: pd.DataFrame, days: pd.DatetimeIndex) -> dict:
    pos, out, by = {}, {}, {t: g for t, g in ledger.groupby("ts")}
    for t in days:
        for r in by.get(t, pd.DataFrame()).itertuples():
            k = (str(r.expiry)[:10], r.type, float(r.strike))
            pos[k] = pos.get(k, 0.0) + float(r.qty)
            if abs(pos[k]) < 1e-9:
                del pos[k]
        out[t] = dict(pos)
    return out


def chain_rows(store: str, und: str, contracts: set, years) -> pd.DataFrame:
    keep = pd.DataFrame(list(contracts), columns=KEY)
    parts = []
    for y in years:
        f = Path(store) / f"underlying={und}" / "clock=daily" / f"year={y}" / "part.parquet"
        if not f.exists():
            continue
        d = pd.read_parquet(f, columns=["ts", *KEY, "bid", "ask", "iv", "spot_bid", "spot_ask", "multiplier"])
        d["expiry"] = d["expiry"].astype(str).str[:10]
        d["strike"] = d["strike"].astype(float)
        for c in ("bid", "ask", "iv", "spot_bid", "spot_ask", "multiplier"):
            d[c] = d[c].astype(float)
        parts.append(d.merge(keep, on=KEY))
    d = pd.concat(parts, ignore_index=True)
    d["mid"] = (d.bid + d.ask) / 2
    d["S"] = (d.spot_bid + d.spot_ask) / 2
    return d.set_index(["ts", *KEY]).sort_index()


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("run")
    p.add_argument("--store", default="store")
    p.add_argument("--und", default="SPY")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    run = Path(a.run)
    led = pd.read_parquet(run / "ledger.parquet")
    daily = pd.read_parquet(run / "daily.parquet")
    days = pd.DatetimeIndex(daily.index)
    bk = books(led, days)
    contracts = {k for b in bk.values() for k in b}
    ch = chain_rows(a.store, a.und, contracts, sorted(set(days.year)))
    mk = MarketData(a.store, "daily", a.und)
    rolls = set(led[led.reason == "open"].ts)
    rows, entry = [], []
    for t0, t1 in zip(days[:-1], days[1:]):
        b = bk[t0]
        if not b:
            continue
        r, q = mk.rate(t0), mk.qyield(t0)
        k = list(b)
        i0 = pd.MultiIndex.from_tuples([(t0, *x) for x in k])
        i1 = pd.MultiIndex.from_tuples([(t1, *x) for x in k])
        x0, x1 = ch.reindex(i0), ch.reindex(i1)
        qty = np.array([b[x] for x in k]) * x0.multiplier.astype(float).fillna(100.0).values
        K = np.array([x[2] for x in k])
        ty = np.array([x[1] for x in k])
        exp = pd.to_datetime([x[0] for x in k]) + pd.Timedelta(hours=16)
        T0 = (exp - t0).total_seconds().values / (365 * 86400)
        T1 = (exp - t1).total_seconds().values / (365 * 86400)
        S0, S1 = np.full(len(k), mk.spot(t0)), np.full(len(k), mk.spot(t1))  # chain spot, parity-filled where missing

        def vol(x, S, T):
            v = x.iv.values.astype(float)
            bad = ~(v > 0.01)
            if bad.any():
                v[bad] = implied_vol(x.mid.values[bad], S[bad], K[bad], T[bad], r, q, ty[bad])
            return v
        s0, s1 = vol(x0, S0, T0), vol(x1, S1, T1)
        g = bs_greeks(S0, K, T0, s0, r, q, ty)
        dS, ds, dt = S1 - S0, s1 - s0, (t1 - t0).days
        terms = dict(delta=g["delta"] * dS, gamma=0.5 * g["gamma"] * dS ** 2, vega=g["vega"] * ds,
                     vanna=g["vanna"] * dS * ds, volga=0.5 * g["volga"] * ds ** 2, theta=g["theta"] * dt)
        act = x1.mid.values - x0.mid.values
        ok = np.isfinite(act) & np.isfinite(ds)
        rec = {n: float(np.sum((v * qty)[ok])) for n, v in terms.items()}
        rec["actual"] = float(np.sum((act * qty)[ok]))
        rec["residual"] = rec["actual"] - sum(rec[n] for n in terms)
        rec.update(book_delta_sh=float(np.sum(qty * g["delta"])), book_vanna_sh_vpt=float(np.sum(qty * g["vanna"]) * 0.01),
                   book_gamma_sh_1pct=float(np.sum(qty * g["gamma"]) * 0.01 * S0[0]),
                   book_vega_vpt=float(np.sum(qty * g["vega"]) * 0.01))
        rec.update(ts=t1, S0=float(np.nanmedian(S0)), dS=float(np.nanmedian(dS)),
                   notional=float(daily.notional.loc[t1]), missing=int((~ok).sum()))
        rows.append(rec)
        if t0 in rolls:
            leg = pd.DataFrame(dict(type=ty, strike=K, qty=qty / 100, iv=s0, delta=g["delta"], vanna=g["vanna"],
                                    vega=g["vega"], gamma=g["gamma"], volga=g["volga"]))
            leg["moneyness"] = K / S0
            entry.append(dict(ts=t0, S=float(np.nanmedian(S0)),
                              delta_sh=float(np.sum(qty * g["delta"])),
                              vanna_sh_per_vpt=float(np.sum(qty * g["vanna"]) * 0.01),
                              vega_per_vpt=float(np.sum(qty * g["vega"]) * 0.01),
                              gamma_sh_per_1pct=float(np.sum(qty * g["gamma"]) * 0.01 * np.nanmedian(S0)),
                              volga_per_vpt2=float(np.sum(qty * g["volga"]) * 1e-4),
                              legs=leg.to_json(orient="records")))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).set_index("ts").to_parquet(out / "attribution.parquet")
    pd.DataFrame(entry).set_index("ts").to_parquet(out / "entry_greeks.parquet")
    print(out)


if __name__ == "__main__":
    main()
