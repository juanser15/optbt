"""Partition manifests and the data version id."""
from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=None)
def file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


VOLATILE = ("created_at",)  # recorded, but not part of the data identity


def data_version(manifests: list[dict]) -> str:
    """sha256 over the sorted manifest JSON (volatile keys excluded), first 12 hex characters."""
    manifests = [{k: v for k, v in m.items() if k not in VOLATILE} for m in manifests]
    blob = json.dumps(sorted(manifests, key=lambda m: json.dumps(m, sort_keys=True, default=str)),
                      sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()[:12]


def read_manifests(part_root: str | Path) -> list[dict]:
    p = Path(part_root) / "manifest.json"
    return json.loads(p.read_text()) if p.exists() else []


def write_manifests(part_root: str | Path, new: list[dict]) -> list[dict]:
    """Merge by partition year (incremental append: other years are kept)."""
    keep = {m["year"]: m for m in read_manifests(part_root)}
    keep.update({m["year"]: m for m in new})
    out = [keep[y] for y in sorted(keep)]
    (Path(part_root) / "manifest.json").write_text(json.dumps(out, indent=1, default=str))
    return out
