"""Runs to report: one daily account-return series per strategy, plus cash, trade count, tag and provenance.

Loaders for the three output shapes optbt writes:
  from_run_dir        CLI run folder (daily.parquet overlay `ret` on notional, metrics.json, meta.json)
  from_accounts       equity panel, one column per account (hmm_surface / hmm_riskoff / hmm_gncollar)
  from_overlay_returns  return panel on notional, one column per strategy (account = cash + r)
Cash is the 3M T-bill / 252 from MarketData.rate_series, as in optbt.metrics.standard.benchmark."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from optbt.metrics.core import to_daily
from optbt.metrics.standard import benchmark

TAGS = ("prereg", "posthoc", "benchmark", "export")


@dataclass(frozen=True)
class Run:
    name: str
    acct: pd.Series          # daily account return, midnight index
    cash: pd.Series          # daily T-bill return on the same days
    trades: int | None
    tag: str
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.tag not in TAGS:
            raise ValueError(f"tag {self.tag!r} not in {TAGS}")


def _cash(market, days) -> pd.Series:
    return benchmark(market, days)[1]


def _read_json(p: Path) -> dict:
    return json.loads(p.read_text()) if p.exists() else {}


def from_run_dir(path, market) -> Run:
    d = Path(path)
    daily = pd.read_parquet(d / "daily.parquet")
    r = to_daily(daily["ret"])
    cash = _cash(market, r.index)
    met, meta = _read_json(d / "metrics.json"), _read_json(d / "meta.json")
    trades = None
    if "n_option_trades" in met:
        trades = int(met["n_option_trades"]) + int(met.get("n_stock_trades", 0))
    return Run(d.name.rstrip("/"), r + cash, cash, trades, meta.get("tag", "posthoc"), meta)


def _clean(col: pd.Series, name: str) -> pd.Series:
    s = col.loc[col.first_valid_index():] if col.first_valid_index() is not None else col.iloc[:0]
    if s.isna().any():
        raise ValueError(f"column {name!r} has interior NaN at {s[s.isna()].index[0].date()}")
    if s.empty:
        raise ValueError(f"column {name!r} is empty")
    return s


def from_accounts(path, columns: dict[str, str], market, trades: dict | None = None, tag: str = "prereg",
                  meta: dict | None = None) -> list[Run]:
    P = pd.read_parquet(path)
    out = []
    for col, label in columns.items():
        if col not in P:
            raise KeyError(f"{col!r} not in {path}")
        eq = _clean(P[col].astype(float), col)
        eq.index = pd.DatetimeIndex(eq.index).normalize()
        acct = eq.pct_change().fillna(0.0)
        out.append(Run(label, acct, _cash(market, acct.index), (trades or {}).get(label), tag,
                       dict(meta or {}, source=str(path), column=col)))
    return out


def from_overlay_returns(path, columns: dict[str, str], market, trades: dict | None = None, tag: str = "export",
                         meta: dict | None = None) -> list[Run]:
    P = pd.read_parquet(path)
    out = []
    for col, label in columns.items():
        if col not in P:
            raise KeyError(f"{col!r} not in {path}")
        r = to_daily(_clean(P[col].astype(float), col))
        cash = _cash(market, r.index)
        out.append(Run(label, r + cash, cash, (trades or {}).get(label), tag,
                       dict(meta or {}, source=str(path), column=col)))
    return out


def spy_run(market, days) -> Run:
    spy, cash = benchmark(market, days)
    return Run("SPY", spy, cash, 1, "benchmark", {"source": "external stock bars, total return"})


def parse_spec(spec: str) -> tuple[str, str | None, str | None]:
    """DIR | FILE.parquet:COLUMN[=Label]. The column may contain ':'; the label is everything after the first '='."""
    i = spec.find(".parquet:")
    if i < 0:
        return spec, None, None
    path, rest = spec[: i + 8], spec[i + 9:]
    col, _, label = rest.partition("=")
    return path, col, (label or None)
