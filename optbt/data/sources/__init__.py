"""Pluggable data sources.

Four kinds, each a small class registered under a name and built from a config dict ({"source": name, **params}):

  chain      QuoteSource: days() -> dates; load(day) -> (defs, quotes); describe(day) -> provenance dict.
             A "priced" chain source (vendor IV/greeks, e.g. CBOE) instead exposes ingest(out_root, clock).
  spot       at(grid: DatetimeIndex) -> Series of underlying prices, point in time; describe().
  rate       rate(day) -> continuous annual rate; asof(day) -> last date used; describe().
  dividends  q(ts, expiry, S, T, r) -> continuous yield per row; describe(day).

Add a provider by writing one class and decorating it with @register(kind, "name"); then use "name" in a config.
Normalised frames are defined in optbt.data.pipeline (DEF_COLUMNS, QUOTE_COLUMNS).
"""
from __future__ import annotations

from typing import Any, Callable

KINDS = ("chain", "spot", "rate", "dividends")
_REG: dict[str, dict[str, type]] = {k: {} for k in KINDS}


def register(kind: str, name: str) -> Callable[[type], type]:
    if kind not in _REG:
        raise KeyError(f"unknown source kind {kind!r}; kinds: {KINDS}")

    def deco(cls: type) -> type:
        _REG[kind][name] = cls
        cls.source_name = name
        return cls
    return deco


def available() -> dict[str, list[str]]:
    return {k: sorted(v) for k, v in _REG.items()}


def create(kind: str, spec: dict[str, Any]):
    spec = dict(spec)
    name = spec.pop("source", None)
    if name not in _REG.get(kind, {}):
        raise KeyError(f"no {kind} source {name!r}; available: {sorted(_REG.get(kind, {}))}")
    return _REG[kind][name](**spec)


from optbt.data.sources import dividends, quotes, rates, spot  # noqa: E402,F401  (register built-ins)
