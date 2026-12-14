"""Read-only access to the Meridium Databento lake. Files are located through the acquisition journals
(raw_path, size, sha256) and every download is verified against them; a mismatch deletes the copy and raises.
Nothing is ever written to the lake."""
from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import pandas as pd

_NAME = re.compile(r"opra-pillar-(\d{8})\.([a-z0-9-]+)\.")


class IntegrityError(RuntimeError):
    pass


class LocalRemote:
    """A lake mounted as a folder (tests, or a synced copy)."""

    def __init__(self, root: str):
        self.root = Path(root)

    def read(self, rel: str, dest: str) -> None:
        shutil.copyfile(self.root / rel, dest)

    def text(self, rel: str) -> str:
        return (self.root / rel).read_text()

    def find_journals(self) -> list[str]:
        return sorted(str(p.relative_to(self.root)) for p in self.root.glob("*/state_*.json")) + \
            sorted(p.name for p in self.root.glob("state_*.json"))

    def __repr__(self):
        return f"LocalRemote({str(self.root)!r})"


class RcloneRemote:
    """The lake on Google Drive through rclone. The rclone config comes base64-encoded in an environment variable
    (a Replit Secret); it is decoded to a 0600 temp file and never printed or logged."""

    def __init__(self, remote: str, config_env: str = "RCLONE_CONFIG_B64", rclone: str | None = None):
        raw = os.environ.get(config_env)
        if not raw:
            raise RuntimeError(f"secret {config_env} is not set")
        fd, path = tempfile.mkstemp(prefix="rclone-", suffix=".conf")
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "wb") as f:
            f.write(base64.b64decode(raw))
        self.remote, self.config_path = remote.rstrip("/"), path
        self.rclone = rclone or os.environ.get("RCLONE_BIN", "rclone")  # OneDrive personal downloads need rclone >= 1.68.2

    def _run(self, *args: str) -> bytes:
        p = subprocess.run([self.rclone, "--config", self.config_path, *args], capture_output=True)
        if p.returncode != 0:  # stderr may echo paths, never the config
            raise RuntimeError(f"rclone {args[0]} failed: {p.stderr.decode(errors='replace')[-300:]}")
        return p.stdout

    def read(self, rel: str, dest: str) -> None:
        self._run("copyto", f"{self.remote}/{rel}", dest)

    def text(self, rel: str) -> str:
        return self._run("cat", f"{self.remote}/{rel}").decode()

    def find_journals(self) -> list[str]:
        out = self._run("lsf", "-R", "--max-depth", "2", "--files-only", "--include", "state_*.json", self.remote)
        return sorted(x for x in out.decode().splitlines() if x)

    def __repr__(self):
        return f"RcloneRemote({self.remote!r})"


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


class MeridiumLake:
    def __init__(self, remote, journals: list[str]):
        self.remote, self.journals = remote, list(journals)
        self.index: dict[str, dict] = {}
        for j in self.journals:
            for job in json.loads(remote.text(j)).get("jobs", {}).values():
                if job.get("phase") != "raw_verified":
                    continue
                for name, e in job.get("files", {}).items():
                    m = _NAME.match(name)
                    if m and name not in self.index:
                        self.index[name] = dict(e, date=pd.Timestamp(m.group(1)), schema=m.group(2), journal=j)

    def days(self, schema: str) -> list[pd.Timestamp]:
        return sorted({e["date"] for e in self.index.values() if e["schema"] == schema})

    def entry(self, day, schema: str) -> dict:
        day = pd.Timestamp(day).normalize()
        for e in self.index.values():
            if e["date"] == day and e["schema"] == schema:
                return e
        raise KeyError(f"{schema} for {day.date()} is not in the Meridium journals (coverage is not assumed)")

    def fetch(self, day, schema: str, dest_dir: str) -> str:
        e = self.entry(day, schema)
        Path(dest_dir).mkdir(parents=True, exist_ok=True)
        dest = str(Path(dest_dir) / e["filename"])
        self.remote.read(e["raw_path"], dest)
        size, sha = os.path.getsize(dest), _sha256(dest)
        if size != int(e["size"]) or sha != e["sha256"]:
            os.remove(dest)
            raise IntegrityError(f"{e['filename']}: size/sha256 do not match the journal")
        return dest
