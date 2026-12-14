"""'Cargar datos': background jobs that fetch the inputs for a date range and build a store the app can run on.

Secrets (environment, e.g. Replit Secrets) — only their presence is ever reported:
  RCLONE_CONFIG_B64    rclone config for the Drive holding the Meridium lake (base64)
  TWELVE_DATA_API_KEY  1-min/daily stock bars and dividends
  FRED_API_KEY         DTB3
Optional: MERIDIUM_REMOTE (default meridium:Meridium/Databento/OPRA_lake_03), MERIDIUM_JOURNALS (comma list of
journal paths inside the lake; found automatically when unset).
"""
from __future__ import annotations

import os
import re
import threading
import traceback
import uuid
from pathlib import Path

import pandas as pd

from optbt.web.spec import SpecError

CLOCKS = ("daily", "all", "1m")
SECRETS = {"meridium": "RCLONE_CONFIG_B64", "twelve_data": "TWELVE_DATA_API_KEY", "fred": "FRED_API_KEY"}
DEFAULT_REMOTE = "meridium:Meridium/Databento/OPRA_lake_03"
MAX_DAYS = 400


def default_lake():
    from optbt.data.fetch.lake import MeridiumLake, RcloneRemote
    remote = RcloneRemote(os.environ.get("MERIDIUM_REMOTE", DEFAULT_REMOTE))
    j = [x.strip() for x in os.environ.get("MERIDIUM_JOURNALS", "").split(",") if x.strip()]
    j = j or remote.find_journals()
    if not j:
        raise RuntimeError("no Meridium journals (state_*.json) found in the lake; set MERIDIUM_JOURNALS")
    return MeridiumLake(remote, j)


class DataLoader:
    def __init__(self, ws, data_dir: str = "data", http_get=None, lake_factory=None):
        self.ws, self.dir = ws, Path(data_dir)
        self.http_get, self.lake_factory = http_get, lake_factory or default_lake
        self.jobs: dict[str, dict] = {}
        self._lake = None
        self._lock = threading.Lock()
        for p in sorted((self.dir / "stores").glob("*")):  # stores built in earlier sessions
            if p.is_dir():
                ws.stores.setdefault(p.name, str(p))

    def status(self) -> dict:
        return dict(secrets={k: bool(os.environ.get(v)) for k, v in SECRETS.items()},
                    remote=os.environ.get("MERIDIUM_REMOTE", DEFAULT_REMOTE), clocks=list(CLOCKS),
                    jobs=[dict(id=k, state=v["state"], name=v["name"]) for k, v in self.jobs.items()])

    def _validate(self, req: dict) -> dict:
        und = str(req.get("underlying", "")).upper().strip()
        if not re.fullmatch(r"[A-Z]{1,6}", und):
            raise SpecError("underlying", "a ticker such as SPY")
        try:
            s, e = pd.Timestamp(req.get("start")), pd.Timestamp(req.get("end"))
        except (ValueError, TypeError):
            raise SpecError("start", "dates as YYYY-MM-DD") from None
        if pd.isna(s) or pd.isna(e):
            raise SpecError("start", "dates as YYYY-MM-DD")
        if e < s:
            raise SpecError("end", "end is before start")
        if (e - s).days > MAX_DAYS:
            raise SpecError("end", f"at most {MAX_DAYS} days per load")
        clocks = list(req.get("clocks") or ["daily", "all"])
        if not clocks or any(c not in CLOCKS for c in clocks):
            raise SpecError("clocks", f"choose from {list(CLOCKS)}")
        missing = [v for v in SECRETS.values() if not os.environ.get(v)]
        if missing:
            raise SpecError("secrets", f"set these Secrets first: {', '.join(missing)}")
        name = req.get("name") or f"{und}-{s:%Y%m%d}-{e:%Y%m%d}"
        if not re.fullmatch(r"[A-Za-z0-9_.-]{1,60}", name):
            raise SpecError("name", "letters, digits, - _ . only")
        return dict(underlying=und, start=s, end=e, clocks=clocks, name=name)

    def start(self, req: dict) -> dict:
        r = self._validate(req)
        jid = uuid.uuid4().hex[:10]
        job = dict(state="running", name=r["name"], log=[], result=None, error=None)
        self.jobs[jid] = job
        threading.Thread(target=self._run, args=(job, r), daemon=True).start()
        return dict(id=jid, name=r["name"])

    def _run(self, job: dict, r: dict) -> None:
        from optbt.data.fetch.loader import fetch_external, load_meridium
        log = job["log"].append
        try:
            with self._lock:  # one load at a time: downloads and the 2-core box are the bottleneck
                if self._lake is None:
                    log("Meridium: reading journals")
                    self._lake = self.lake_factory()
                lo, hi = pd.Timestamp(r["start"]).normalize(), pd.Timestamp(r["end"]).normalize()
                avail = sorted(set(self._lake.days("cbbo-1m")) & set(self._lake.days("definition")))
                days = [d for d in avail if lo <= d <= hi]
                if not days:
                    span = f" (available: {avail[0].date()}..{avail[-1].date()}, {len(avail)} days)" if avail else ""
                    raise ValueError(f"no Meridium cbbo-1m + definition days in {lo.date()}..{hi.date()}{span}")
                log(f"Meridium: {len(days)} day(s) in {lo.date()}..{hi.date()} ({days[0].date()}..{days[-1].date()})")
                ext = self.dir / "external" / r["name"]
                fetch_external(r["underlying"], days[0], days[-1], str(ext), os.environ[SECRETS["twelve_data"]],
                               os.environ[SECRETS["fred"]], progress=log, http_get=self.http_get)
                store = self.dir / "stores" / r["name"]
                res = load_meridium(self._lake, r["underlying"], days[0], days[-1], str(store),
                                    clocks=tuple(r["clocks"]), external_dir=str(ext), work_dir=str(self.dir / "work"),
                                    progress=log)
                with self.ws._lock:
                    self.ws.stores[r["name"]] = str(store)
                    self.ws._cache = {k: v for k, v in self.ws._cache.items() if k[0] != r["name"]}
                job["result"] = dict(res, store=r["name"])
                job["state"] = "done"
        except Exception as e:  # reported to the page; never contains secrets (keys are not in messages)
            job["error"] = f"{type(e).__name__}: {e}"
            log("error: " + job["error"])
            log(traceback.format_exc(limit=3).splitlines()[-1])
            job["state"] = "error"

    def job(self, jid: str) -> dict:
        if jid not in self.jobs:
            raise KeyError(jid)
        j = self.jobs[jid]
        return dict(id=jid, state=j["state"], name=j["name"], log=list(j["log"]), result=j["result"], error=j["error"])
