"""Canonical option-chain contract. One row per (ts, expiry, type, strike)."""
from __future__ import annotations

import pandas as pd

CHAIN_COLUMNS: tuple[str, ...] = ("ts", "underlying", "expiry", "type", "strike", "root", "bid", "ask", "iv",
                                  "delta", "gamma", "vega", "theta", "oi", "spot_bid", "spot_ask")
# provenance columns written by adapters (optional for validation)
OPTIONAL_COLUMNS: tuple[str, ...] = ("multiplier", "iv_source")
KEY: tuple[str, ...] = ("ts", "expiry", "type", "strike")


def validate_chain(df: pd.DataFrame) -> None:
    """Raise ValueError on missing columns, crossed quotes (bid > ask) or duplicate keys."""
    missing = [c for c in CHAIN_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"chain missing columns: {missing}")
    crossed = df.bid > df.ask
    if crossed.any():
        raise ValueError(f"bid > ask on {int(crossed.sum())} rows, first: {df[crossed].iloc[0][list(KEY)].to_dict()}")
    dup = df.duplicated(list(KEY))
    if dup.any():
        raise ValueError(f"duplicate keys on {int(dup.sum())} rows, first: {df[dup].iloc[0][list(KEY)].to_dict()}")
