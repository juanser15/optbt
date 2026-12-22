"""Synchronise in-the-money daily bars with the close.

A daily trade bar is the last trade, which for a deep ITM contract can be hours old while the underlying moved. The OTM
option at the same strike trades much later in the day and has little delta, so its price is close to synchronous. Put-call
parity with the official close then gives the ITM price:
    C - P = S - PV(dividends with ex-date in (day, expiry]) - K exp(-rT)
American contracts are floored at intrinsic. Early-exercise premium above that is ignored (small for the tenors used).
Dividends are the realised ones: amounts are declared weeks ahead, so this is a mild approximation for long tenors.

price_src: 'trade' (OTM, own trade), 'parity' (ITM from its OTM partner; volume 0 if it did not trade itself),
'intrinsic_floor' / 'trade_itm' (ITM with no partner: own trade, floored at intrinsic)."""
from __future__ import annotations

import numpy as np
import pandas as pd

KEY = ["day", "root", "expiry", "strike"]


def sync_itm(cb: pd.DataFrame, spot_close: pd.Series, rate, divs: pd.Series, european: bool = False) -> pd.DataFrame:
    """cb: consolidated bars; spot_close: official close by day; rate(day) -> cc rate; divs: $ by ex-date."""
    cb = cb.copy()
    S = spot_close.reindex(cb["day"]).to_numpy(float)
    cb = cb[np.isfinite(S)].copy()
    S = S[np.isfinite(S)]
    cb["_S"] = S
    otm = np.where(cb["type"] == "C", cb["strike"] >= S, cb["strike"] < S)
    o = cb[otm].copy()
    o["price_src"] = "trade"
    # every OTM trade implies its ITM partner at the same strike
    p = o.copy()
    p["type"] = np.where(o["type"] == "C", "P", "C")
    T = ((p["expiry"] - p["day"]).dt.days / 365.0).to_numpy(float)
    rm = {d: rate(d) for d in p["day"].unique()}
    r = p["day"].map(rm).to_numpy(float)
    dv = divs.sort_index()
    cum = np.concatenate([[0.0], dv.to_numpy(float).cumsum()])
    ix = dv.index.values.astype("datetime64[ns]")
    D = (cum[np.searchsorted(ix, p["expiry"].values.astype("datetime64[ns]"), side="right")]
         - cum[np.searchsorted(ix, p["day"].values.astype("datetime64[ns]"), side="right")])
    K, s = p["strike"].to_numpy(float), p["_S"].to_numpy(float)
    c_minus_p = s - D - K * np.exp(-r * T)
    sign = np.where(p["type"] == "C", 1.0, -1.0)
    px = o["ref"].to_numpy(float) + sign * c_minus_p
    px = np.maximum(px, 0.01 if european else np.maximum(sign * (s - K), 0.01))
    for c in ("ref", "lo", "hi"):
        p[c] = px
    p["price_src"] = "parity"
    own = cb.loc[~otm, KEY + ["type", "volume", "venues"]]
    p = p.drop(columns=["volume", "venues"]).merge(own, on=KEY + ["type"], how="left", validate="one_to_one")
    p["volume"], p["venues"] = p["volume"].fillna(0), p["venues"].fillna(0)
    # ITM trades with no OTM partner
    q = cb[~otm].merge(p[KEY + ["type"]].assign(_has=True), on=KEY + ["type"], how="left", validate="one_to_one")
    q = q[q["_has"].isna()].drop(columns="_has")
    intr = np.where(q["type"] == "C", q["_S"] - q["strike"], q["strike"] - q["_S"])
    low = (q["ref"].to_numpy(float) < intr) & (not european)
    q["price_src"] = np.where(low, "intrinsic_floor", "trade_itm")
    q["ref"] = np.where(low, intr, q["ref"])
    out = pd.concat([o, p[o.columns], q[o.columns]], ignore_index=True).drop(columns="_S")
    out[["volume", "venues"]] = out[["volume", "venues"]].astype("int64")
    return out.sort_values(["day", "root", "expiry", "type", "strike"], kind="stable").reset_index(drop=True)
