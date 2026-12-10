"""Append-only run registry: every study run is either preregistered (hypothesis and pass criteria written before
the run, checked against the same config_hash afterwards) or explicitly tagged post hoc."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Registry:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def _entries(self) -> list[dict]:
        if not self.path.exists():
            return []
        return [json.loads(l) for l in self.path.read_text().splitlines() if l.strip()]

    def _append(self, e: dict) -> dict:
        with self.path.open("a") as f:
            f.write(json.dumps(e, default=str) + "\n")
        return e

    def preregister(self, name: str, strategy, hypothesis: str, criteria: dict) -> dict:
        if any(e["name"] == name and e["tag"] == "prereg" for e in self._entries()):
            raise ValueError(f"{name!r} is already preregistered")
        return self._append(dict(name=name, tag="prereg", status="pending", created_at=_now(),
                                 config_hash=strategy.config_hash(), hypothesis=hypothesis, criteria=criteria))

    def complete(self, name: str, strategy, result, metrics: dict, passed: bool | None = None) -> dict:
        pre = [e for e in self._entries() if e["name"] == name and e["tag"] == "prereg" and e["status"] == "pending"]
        if not pre:
            raise KeyError(f"{name!r} has no pending preregistration; record it with posthoc() instead")
        if strategy.config_hash() != pre[-1]["config_hash"]:
            raise ValueError(f"config_hash {strategy.config_hash()} differs from the preregistered "
                             f"{pre[-1]['config_hash']} for {name!r}")
        return self._append(dict(name=name, tag="prereg", status="done", created_at=_now(), **_prov(result),
                                 config_hash=strategy.config_hash(), hypothesis=pre[-1]["hypothesis"],
                                 criteria=pre[-1]["criteria"], metrics=metrics, passed=passed))

    def posthoc(self, name: str, strategy, result, metrics: dict, note: str = "") -> dict:
        return self._append(dict(name=name, tag="posthoc", status="done", created_at=_now(), **_prov(result),
                                 config_hash=strategy.config_hash(), note=note, metrics=metrics))

    def table(self) -> pd.DataFrame:
        return pd.DataFrame(self._entries())


def _prov(result) -> dict:
    m = getattr(result, "meta", {}) or {}
    return {k: m.get(k) for k in ("data_version", "market_version", "code_version", "engine", "start", "end")}
