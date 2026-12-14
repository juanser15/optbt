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
from optbt.metrics.attribution import BUCKETS, waterfall  # noqa: E402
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


def _book_iv(qty, g, T0, s0, mid) -> float:
    """Vega-weighted IV of live legs: more than 2 days left, |delta| within 5-95, mid at least 0.10."""
    wv = np.abs(qty * g["vega"]) * (T0 > 2 / 365) * (np.abs(g["delta"]) > 0.05) * (np.abs(g["delta"]) < 0.95) * (np.nan_to_num(mid) >= 0.10)
    return float(np.nansum(wv * s0) / np.nansum(wv)) if np.nansum(wv) > 0 else float("nan")


def clean_spikes(ch: pd.DataFrame, mk, jump: float = 0.05, agree: float = 0.02) -> pd.DataFrame:
    """One-day quote spikes: a contract whose implied vol jumps > `jump` vs the average of the sessions before and
    after, while those two agree within `agree`, is re-marked at that average vol (flag `spike`)."""
    d = ch.reset_index()
    ts = d.ts.unique()
    S = pd.Series({t: mk.spot(t) for t in ts}); R = pd.Series({t: mk.rate(t) for t in ts}); Q = pd.Series({t: mk.qyield(t) for t in ts})
    d["S"] = d.ts.map(S).values
    T = ((pd.to_datetime(d.expiry) + pd.Timedelta(hours=16)) - d.ts).dt.total_seconds().values / (365 * 86400)
    d["T"] = np.maximum(T, 1 / 365 / 24)
    d["r"], d["q"] = d.ts.map(R).values, d.ts.map(Q).values
    d["ivm"] = np.nan
    for (rr, qq), g in d.groupby(["r", "q"]):
        d.loc[g.index, "ivm"] = implied_vol(g.mid.values, g.S.values, g.strike.values, g["T"].values, rr, qq, g.type.values)
    d = d.sort_values(["expiry", "type", "strike", "ts"])
    grp = d.groupby(["expiry", "type", "strike"]).ivm
    prev, nxt = grp.shift(1), grp.shift(-1)
    avg = (prev + nxt) / 2
    spike = ((d.ivm - avg).abs() > jump) & ((prev - nxt).abs() < agree) & (d["T"] > 3 / 365)
    d["spike"] = spike.values
    if spike.any():
        from optbt.pricing.bs import bs_price
        x = d[spike]
        d.loc[spike, "mid"] = [float(bs_price(a.S, a.strike, a.T, v, a.r, a.q, a.type)) for a, v in zip(x.itertuples(), avg[spike])]
        d.loc[spike, "iv"] = avg[spike].values
    print(f"spikes re-marked: {int(spike.sum())}")
    return d.drop(columns=["T", "r", "q", "ivm"]).set_index(["ts", *KEY]).sort_index()


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("run")
    p.add_argument("--store", default="store")
    p.add_argument("--und", default="SPY")
    p.add_argument("--out", required=True)
    p.add_argument("--smiles", help="smile table from tools/smile_table.py: splits the vega bucket by smile move")
    a = p.parse_args(argv)
    run = Path(a.run)
    led = pd.read_parquet(run / "ledger.parquet")
    daily = pd.read_parquet(run / "daily.parquet")
    days = pd.DatetimeIndex(daily.index)
    bk = books(led, days)
    contracts = {k for b in bk.values() for k in b}
    ch = chain_rows(a.store, a.und, contracts, sorted(set(days.year)))
    mk = MarketData(a.store, "daily", a.und)
    SM, BETA = {}, None
    if a.smiles:
        from optbt.metrics.smile import constant_maturity, spot_vol_beta
        tab = pd.read_parquet(a.smiles)
        SM = {(t, e): (y, kp, ivp) for t, e, y, kp, ivp in zip(tab.ts, tab.expiry, tab.b, tab.kp, tab.ivp)}
        cm = constant_maturity(tab, 30)
        BETA = spot_vol_beta(cm.a, pd.Series([mk.spot(t) for t in cm.index], index=cm.index))
    ch = clean_spikes(ch, mk)
    rolls = set(led[led.reason == "open"].ts)
    rows, entry = [], []
    nextday = dict(zip(days[:-1], days[1:]))
    marks: dict = {}
    sig: dict = {}
    for t0, t1 in zip(days[:-1], days[1:]):
        b = bk[t0]
        if not b:
            continue
        r, q = mk.rate(t0), mk.qyield(t0)
        k = list(b)
        x0 = ch.reindex(pd.MultiIndex.from_tuples([(t0, *x) for x in k]))
        x1 = ch.reindex(pd.MultiIndex.from_tuples([(t1, *x) for x in k]))
        qty = np.array([b[x] for x in k]) * 100.0
        K = np.array([x[2] for x in k])
        ty = np.array([x[1] for x in k])
        exp = pd.to_datetime([x[0] for x in k]) + pd.Timedelta(hours=16)
        # Saturday-dated expiries (pre-2015) settle on the Friday session: expiry = last session on or before
        T0 = np.maximum((exp - t0).total_seconds().values / (365 * 86400), 0.0)
        T1 = np.maximum((exp - t1).total_seconds().values / (365 * 86400), 0.0)
        nxt = nextday.get(t1, pd.Timestamp.max)
        ed = exp.normalize()
        expired = np.asarray((ed >= t1.normalize()) & (ed < nxt.normalize()))  # t1 is the last session on/before expiry
        T1 = np.where(expired, 0.0, T1)
        S0, S1 = mk.spot(t0), mk.spot(t1)
        m0 = x0.mid.values.astype(float)
        m0 = np.where(np.isfinite(m0), m0, [marks.get(x, np.nan) for x in k])  # no quote at t0: yesterday's mark
        x0 = x0.assign(mid=m0)

        def vol(x, S, T, prev=None):
            v = implied_vol(x.mid.values.astype(float), S, K, np.maximum(T, 1 / 365 / 24), r, q, ty)
            ven = x.iv.values.astype(float)
            v = np.where(np.isfinite(v), v, np.where(ven > 0.01, ven, np.nan))
            # no time value outside the spread (deep ITM, or bid 0): the quote says nothing about vol
            intr = np.where(ty == "C", np.maximum(S - K, 0), np.maximum(K - S, 0))
            spr = (x.ask.values.astype(float) - x.bid.values.astype(float))
            v = np.where(x.mid.values.astype(float) - intr <= np.maximum(spr, 0.01), np.nan, v)
            if prev is not None:
                v = np.where(np.isfinite(v), v, prev)
            return v
        s0 = vol(x0, S0, T0, prev=np.array([sig.get(x, np.nan) for x in k]))
        s0 = np.where(np.isfinite(s0), s0, np.nanmedian(s0) if np.isfinite(s0).any() else 0.3)
        s1 = np.where(expired, s0, vol(x1, S1, T1, prev=s0))
        for x, v in zip(k, s1):
            sig[x] = v
        w = waterfall(S0, S1, s0, s1, K, np.maximum(T0, 1e-6), T1, r, q, ty)
        mid1 = x1.mid.values.astype(float)
        intr1 = np.where(ty == "C", np.maximum(S1 - K, 0), np.maximum(K - S1, 0))
        v1 = np.where(expired, intr1, mid1)
        stale = ~np.isfinite(v1)
        v1 = np.where(stale, m0 + w["model"], v1)  # no quote: carry the model move
        act = v1 - m0
        for x, v in zip(k, v1):
            marks[x] = v
        rec = {n: float(np.nansum(w[n] * qty)) for n in BUCKETS}
        rec["actual"] = float(np.nansum(act * qty))
        rec["residual"] = rec["actual"] - sum(rec[n] for n in BUCKETS)
        g = bs_greeks(S0, K, np.maximum(T0, 1e-6), s0, r, q, ty)
        if a.smiles:
            from optbt.metrics.smile import CURVE_PARTS as SMILE_PARTS, curve, split_dsigma_curve
            vq = g["vega"] * qty
            F0 = S0 * np.exp((r - q) * T0); F1 = S1 * np.exp((r - q) * T1)
            k0, k1 = np.log(K / F0), np.log(K / F1)
            parts = {n: np.zeros(len(k)) for n in SMILE_PARTS}
            for i, x in enumerate(k):
                if expired[i]:
                    continue
                p0, p1 = SM.get((t0, x[0])), SM.get((t1, x[0]))
                ds = s1[i] - s0[i]
                if p0 is None or p1 is None or not (p0[1][0] <= k0[i] <= p0[1][-1]) or not (p1[1][0] <= k1[i] <= p1[1][-1]):
                    parts["outside"][i] = ds  # no smile quoted at this strike's moneyness on one of the two days
                    continue
                sp = split_dsigma_curve(np.array([ds]), k0[i:i + 1], k1[i:i + 1], curve(p0[1], p0[2]), curve(p1[1], p1[2]),
                                        p0[0], p1[0])
                for n in SMILE_PARTS[:-1]:
                    parts[n][i] = sp[n][0]
            for n in SMILE_PARTS:
                rec["vega_" + n] = float(np.nansum(vq * parts[n]))
            bt = float(BETA.get(t0, np.nan)) if BETA is not None else np.nan
            bS = bt / S0 if np.isfinite(bt) else 0.0  # dsigma per $ of spot
            dS = S1 - S0
            rec["vega_spot"] = float(np.nansum(vq * np.where(expired, 0.0, bS * dS)))  # vol move implied by spot
            rec["vega_surprise"] = rec["vega"] - rec["vega_spot"]
            rec.update(beta=bt,
                       book_dsh_eff=float(np.sum(qty * (g["delta"] + g["vega"] * bS))),
                       book_gamma_eff_1pct=float(np.sum(qty * (g["gamma"] + 2 * bS * g["vanna"] + bS ** 2 * g["volga"])) * 0.01 * S0),
                       book_skew_vega=float(np.sum(vq * k0)), book_curv_vega=float(np.sum(vq * k0 ** 2)))
        rec.update(book_delta_sh=float(np.sum(qty * g["delta"])),
                   book_gamma_sh_1pct=float(np.sum(qty * g["gamma"]) * 0.01 * S0),
                   book_vega_vpt=float(np.sum(qty * g["vega"]) * 0.01),
                   book_vanna_sh_vpt=float(np.sum(qty * g["vanna"]) * 0.01),
                   book_volga_vpt2=float(np.sum(qty * g["volga"]) * 1e-4),
                   book_theta_day=float(np.sum(qty * g["theta"])),
                   book_iv=_book_iv(qty, g, T0, s0, m0),
                   ts=t1, t0=t0, S0=float(S0), S1=float(S1), notional=float(daily.notional.loc[t1]),
                   stale=int(stale.sum()), expired=int(expired.sum()))
        rows.append(rec)
        if t0 in rolls:
            leg = pd.DataFrame(dict(type=ty, strike=K, qty=qty / 100, iv=s0, delta=g["delta"], vanna=g["vanna"],
                                    vega=g["vega"], gamma=g["gamma"], volga=g["volga"], expiry=[x[0] for x in k]))
            entry.append(dict(ts=t0, S=float(S0), delta_sh=rec["book_delta_sh"], vanna_sh_per_vpt=rec["book_vanna_sh_vpt"],
                              vega_per_vpt=rec["book_vega_vpt"], gamma_sh_per_1pct=rec["book_gamma_sh_1pct"],
                              volga_per_vpt2=rec["book_volga_vpt2"], legs=leg.to_json(orient="records")))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).set_index("ts").to_parquet(out / "attribution.parquet")
    pd.DataFrame(entry).set_index("ts").to_parquet(out / "entry_greeks.parquet")
    print(out)


if __name__ == "__main__":
    main()
