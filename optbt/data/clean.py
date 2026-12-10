"""Per-contract quote cleaning: stub quotes and missing snapshots become forward-filled, flagged values."""
from __future__ import annotations

import numpy as np
import pandas as pd

VALUE_COLS = ("mid", "spr", "iv", "delta", "gamma", "vega", "theta", "bid")
OUT_COLS = VALUE_COLS + ("stub", "stale_days")
STUB_FLOOR = 0.20      # $ spread below which a quote is never called a stub
STUB_REL = 0.9         # spread / mid above which a quote may be a stub
STUB_MULT = 4.0        # ... if the spread is also > STUB_MULT x trailing median two-sided spread
MED_WINDOW, MED_MIN = 21, 3


def _source_hash() -> str:
    import hashlib
    from pathlib import Path
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:12]


CLEAN_VERSION = _source_hash()  # cleaned-series caches are keyed by this, so a rule change never serves stale series


def clean_contract(df: pd.DataFrame, calendar: pd.DatetimeIndex) -> pd.DataFrame:
    """Clean one contract's quotes onto the clock calendar.

    df: rows of a single (expiry, type, strike) with canonical chain columns; any order.
    Returns a frame indexed by calendar ∩ [first quote ts, expiry date] with VALUE_COLS (per share, vendor greeks),
    `stub` (the row's own quote was a stub) and `stale_days` (consecutive calendar steps carried from the last
    valid quote: snapshots on the 'all' clock, days on the daily clock).

    Rules (from the 2026-12-10 studies, made causal):
      no-quote rows (ask <= 0) are missing;
      med = trailing median spread over the previous MED_WINDOW two-sided rows (bid > 0), min MED_MIN, carried forward;
      stub = spr/mid > 0.9 and spr > max(0.20, 4*med); before MED_MIN two-sided rows exist only the 0.20 floor applies;
      stub and missing rows are forward-filled column-wise from earlier rows only;
      rows whose vendor greeks are missing (IV <= 0 or delta == 0) keep their quote and carry the greeks.
    """
    if df.empty:
        return pd.DataFrame(columns=list(OUT_COLS), index=pd.DatetimeIndex([], name="ts"))
    expiry = pd.Timestamp(df["expiry"].iloc[0])
    g = df[df.ask > 0].sort_values("ts").drop_duplicates("ts").set_index("ts")
    mid = (g.bid + g.ask) / 2.0
    spr = g.ask - g.bid
    med = spr.where(g.bid > 0).rolling(MED_WINDOW, min_periods=MED_MIN).median().shift(1).ffill()
    thr = np.maximum(STUB_FLOOR, STUB_MULT * med.fillna(0.0))
    stub = (spr / mid.replace(0.0, np.nan) > STUB_REL) & (spr > thr)
    vals = pd.DataFrame({"mid": mid, "spr": spr, "iv": g.iv, "delta": g.delta, "gamma": g.gamma, "vega": g.vega,
                         "theta": g.theta, "bid": g.bid})
    vals[stub] = np.nan
    # vendor greeks missing on a quoted row (IV <= 0 or delta exactly 0): keep the quote, carry the greeks
    nog = (g.iv <= 0) | (g.delta == 0)
    vals.loc[nog, ["iv", "delta", "gamma", "vega", "theta"]] = np.nan
    first = df.ts.min()
    idx = calendar[(calendar >= first) & (calendar.normalize() <= expiry)]
    out = vals.reindex(idx)
    valid = out["mid"].notna()
    out = out.ffill()
    out["stub"] = stub.reindex(idx, fill_value=False).astype(bool)
    out["stale_days"] = (~valid).astype(int).groupby(valid.cumsum()).cumsum().astype(np.int32)
    out.index.name = "ts"
    return out
