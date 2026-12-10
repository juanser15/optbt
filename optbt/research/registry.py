"""Append-only, hash-chained run registry.

A preregistered test is written before its run with the hypothesis, machine-readable pass criteria and everything
that pins the experiment: config_hash, data_version, market_version, a clean code_version, the requested window,
close_at_end and the store clock.
complete() checks the run's own provenance (result.meta) against that record, evaluates the criteria itself and can
be called once. Anything not preregistered is recorded with posthoc(). Each line carries the sha of the previous
line, so an edited, reordered or deleted line fails verify().

criteria: {metric: [op, threshold]} with op in > >= < <=; a test passes when every criterion holds."""
from __future__ import annotations

import hashlib
import json
import math
import operator
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

OPS = {">": operator.gt, ">=": operator.ge, "<": operator.lt, "<=": operator.le}
PINNED = ("config_hash", "data_version", "market_version", "code_version", "window", "close_at_end", "clock")
GENESIS = "0" * 64
REGISTRY = Path(__file__).resolve().parents[2] / "registry" / "registry.jsonl"  # tracked in git


class RegistryError(RuntimeError):
    """The registry file does not verify (edited, reordered or truncated)."""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _plain(x):
    if isinstance(x, dict):
        return {str(k): _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    if isinstance(x, np.generic):
        x = x.item()
    if isinstance(x, float) and not math.isfinite(x):
        return None
    if isinstance(x, (str, int, float, bool, type(None))):
        return x
    return str(x)


def _sha(e: dict) -> str:
    return hashlib.sha256(json.dumps({k: v for k, v in e.items() if k != "sha"}, sort_keys=True).encode()).hexdigest()


def _window(start, end) -> list:
    return [None if start is None else str(start), None if end is None else str(end)]


def _check_criteria(criteria: dict) -> dict:
    for k, v in criteria.items():
        if not (isinstance(v, (list, tuple)) and len(v) == 2 and v[0] in OPS and isinstance(v[1], (int, float))):
            raise ValueError(f"criterion {k!r}: {v!r} is not [operator, number] with operator in {sorted(OPS)}")
    return {k: [v[0], float(v[1])] for k, v in criteria.items()}


def evaluate(criteria: dict, metrics: dict) -> bool | None:
    if not criteria:
        return None
    missing = [k for k in criteria if k not in metrics]
    if missing:
        raise KeyError(f"metrics lack the preregistered criteria {missing}")
    vals = {k: metrics[k] for k in criteria}
    return all(v is not None and math.isfinite(float(v)) and OPS[op](float(v), thr)
               for (op, thr), v in ((criteria[k], vals[k]) for k in criteria))


class Registry:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    # ---- storage ----------------------------------------------------------------------------------------------
    def _entries(self) -> list[dict]:
        if not self.path.exists():
            return []
        out, prev = [], GENESIS
        for n, line in enumerate(self.path.read_text().splitlines(), 1):
            if not line.strip():
                continue
            e = json.loads(line)
            if e.get("prev") != prev or e.get("sha") != _sha(e):
                raise RegistryError(f"{self.path} line {n} does not verify (edited, reordered or a line removed)")
            out.append(e)
            prev = e["sha"]
        return out

    def verify(self) -> int:
        """Number of entries; raises RegistryError when the chain is broken."""
        return len(self._entries())

    def _append(self, e: dict) -> dict:
        prior = self._entries()
        e = _plain(dict(e, created_at=_now(), prev=prior[-1]["sha"] if prior else GENESIS))
        e["sha"] = _sha(e)
        with self.path.open("a") as f:
            f.write(json.dumps(e, sort_keys=True) + "\n")
        return e

    def table(self) -> pd.DataFrame:
        return pd.DataFrame(self._entries())

    def pending(self, name: str) -> dict | None:
        es = self._entries()
        pre = [e for e in es if e["name"] == name and e["tag"] == "prereg" and e["status"] == "pending"]
        return pre[-1] if pre else None

    # ---- records ----------------------------------------------------------------------------------------------
    def preregister(self, name: str, strategy, hypothesis: str, criteria: dict, store, market, start=None, end=None,
                    close_at_end: bool = True, code_version: str | None = None) -> dict:
        from optbt.engine import loop
        cv = loop.code_version() if code_version is None else code_version
        if cv.endswith("-dirty") or cv == "unknown":
            raise ValueError(f"code_version {cv!r}: commit the package before preregistering (dirty or unknown tree)")
        crit = _check_criteria(criteria)
        rec = dict(config_hash=strategy.config_hash(), data_version=store.data_version, market_version=market.version,
                   code_version=cv, window=_window(start, end), close_at_end=bool(close_at_end), clock=store.clock)
        es = self._entries()
        if any(e["name"] == name for e in es):
            raise ValueError(f"{name!r} is already in the registry")
        same = [e["name"] for e in es if e["tag"] == "prereg" and e["status"] == "pending"
                and all(e.get(k) == v for k, v in rec.items())]
        if same:
            raise ValueError(f"an identical experiment is already preregistered as {same[0]!r}")
        return self._append(dict(name=name, tag="prereg", status="pending", hypothesis=hypothesis, criteria=crit,
                                 **rec))

    def complete(self, name: str, result, metrics: dict) -> dict:
        es = self._entries()
        if any(e["name"] == name and e["status"] == "done" for e in es):
            raise ValueError(f"{name!r} is already completed")
        pre = [e for e in es if e["name"] == name and e["tag"] == "prereg" and e["status"] == "pending"]
        if not pre:
            raise KeyError(f"{name!r} has no pending preregistration; record it with posthoc() instead")
        pre = pre[-1]
        meta = _plain(getattr(result, "meta", {}) or {})
        for k in PINNED:
            if meta.get(k) != pre[k]:
                raise ValueError(f"{k}: the run has {meta.get(k)!r}, the preregistration {pre[k]!r} ({name!r})")
        passed = evaluate(pre["criteria"], metrics)
        return self._append(dict(name=name, tag="prereg", status="done", hypothesis=pre["hypothesis"],
                                 criteria=pre["criteria"], prereg_sha=pre["sha"], metrics=metrics, passed=passed,
                                 **{k: pre[k] for k in PINNED}, **_extent(meta)))

    def posthoc(self, name: str, result, metrics: dict, note: str = "") -> dict:
        if any(e["name"] == name for e in self._entries()):
            raise ValueError(f"{name!r} is already in the registry")
        meta = _plain(getattr(result, "meta", {}) or {})
        return self._append(dict(name=name, tag="posthoc", status="done", note=note, metrics=metrics,
                                 **{k: meta.get(k) for k in PINNED}, **_extent(meta)))


def _extent(meta: dict) -> dict:
    return {k: meta.get(k) for k in ("engine", "start", "end")}
