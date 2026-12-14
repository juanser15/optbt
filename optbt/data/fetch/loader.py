"""Date range -> store. Option days come from the Meridium lake (journal-verified, raw deleted after extracting the
underlying); external inputs (1m and daily bars, dividends, DTB3) are files in external_dir, which fetch_external
can fill from Twelve Data and FRED."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Callable

import pandas as pd

from optbt.data.fetch import apis


def external_paths(external_dir: str, underlying: str) -> dict[str, Path]:
    e = Path(external_dir)
    return dict(bars_1m=e / f"{underlying}_1min.csv", bars_1d=e / f"{underlying}_1day.csv",
                divs=e / f"{underlying}_div.json", rate=e / "DTB3.csv")


def fetch_external(underlying: str, start, end, external_dir: str, td_key: str, fred_key: str,
                   progress: Callable[[str], None] = print, http_get=None) -> dict[str, Path]:
    """Twelve Data 1-min bars for [start, end], daily bars and dividends with ~2 years of history (dividend
    projection and trailing yield need it), FRED DTB3 from 30 days before start."""
    p = external_paths(external_dir, underlying)
    s, e = pd.Timestamp(start), pd.Timestamp(end)
    progress(f"Twelve Data: {underlying} 1-min bars {s.date()}..{e.date()}")
    apis.twelve_data_bars(underlying, s, e, "1min", td_key, str(p["bars_1m"]), http_get=http_get, progress=progress)
    progress(f"Twelve Data: {underlying} daily bars and dividends")
    apis.twelve_data_bars(underlying, s - pd.Timedelta(days=400), e, "1day", td_key, str(p["bars_1d"]),
                          http_get=http_get, progress=progress)
    apis.twelve_data_dividends(underlying, s - pd.Timedelta(days=760), e, td_key, str(p["divs"]), http_get=http_get)
    progress("FRED: DTB3")
    apis.fred_series("DTB3", s - pd.Timedelta(days=30), e, fred_key, str(p["rate"]), http_get=http_get)
    return p


def _extract(lake, day, underlying: str, raw_dir: Path, subset: Path) -> tuple[str, str]:
    stem = f"opra-pillar-{pd.Timestamp(day):%Y%m%d}"
    d_out = subset / f"{stem}.{underlying}.definition.parquet"
    q_out = subset / f"{stem}.{underlying}.cbbo-1m.parquet"
    if d_out.exists() and q_out.exists():
        return str(d_out), str(q_out)
    subset.mkdir(parents=True, exist_ok=True)
    raw_d = lake.fetch(day, "definition", str(raw_dir))
    raw_q = lake.fetch(day, "cbbo-1m", str(raw_dir))
    try:
        if raw_q.endswith(".parquet"):
            os.replace(raw_d, d_out)
            os.replace(raw_q, q_out)
        else:
            from optbt.data.adapters.databento import extract_dbn
            extract_dbn(raw_d, raw_q, underlying, str(subset))
    finally:
        for f in (raw_d, raw_q):
            if os.path.exists(f):
                os.remove(f)
    return str(d_out), str(q_out)


def write_market(store_dir: str, ext: dict[str, Path]) -> None:
    mk = Path(store_dir) / "market"
    mk.mkdir(parents=True, exist_ok=True)
    r = pd.read_csv(ext["rate"], parse_dates=["date"]).dropna()
    pd.DataFrame({"irx": r["value"].values}, index=pd.DatetimeIndex(r["date"])).to_parquet(mk / "irx.parquet")
    b = pd.read_csv(ext["bars_1d"], parse_dates=["datetime"])
    pd.DataFrame({"close": b["close"].values}, index=pd.DatetimeIndex(b["datetime"].dt.normalize())
                 ).to_parquet(mk / "spy_close.parquet")
    d = json.loads(Path(ext["divs"]).read_text())["dividends"]
    pd.DataFrame({"div": [float(x["amount"]) for x in d]}, index=pd.to_datetime([x["ex_date"] for x in d])
                 ).to_parquet(mk / "spy_div.parquet")


def load_meridium(lake, underlying: str, start, end, store_dir: str, clocks=("daily", "all"),
                  external_dir: str = "data/external", work_dir: str = "data/work",
                  progress: Callable[[str], None] = print) -> dict:
    from optbt.data.pipeline import ingest
    from optbt.data.sources.dividends import ExDateHistory
    from optbt.data.sources.quotes import DatabentoParquet
    from optbt.data.sources.rates import SeriesFile
    from optbt.data.sources.spot import BarsFile

    ext = external_paths(external_dir, underlying)
    missing = [k for k, v in ext.items() if not v.exists()]
    if missing:
        raise FileNotFoundError(f"external inputs missing: {', '.join(missing)} (run fetch_external first)")
    lo, hi = pd.Timestamp(start).normalize(), pd.Timestamp(end).normalize()
    have_defs = set(lake.days("definition"))
    days = [d for d in lake.days("cbbo-1m") if lo <= d <= hi and d in have_defs]
    if not days:
        raise ValueError(f"no Meridium cbbo-1m + definition days in {lo.date()}..{hi.date()}")
    work = Path(work_dir)
    subset, raw = work / "subset", work / "raw"
    for i, d in enumerate(days, 1):
        progress(f"[{i}/{len(days)}] {d.date()}: Meridium download, SHA-256 check, {underlying} extract")
        _extract(lake, d, underlying, raw, subset)
    tmpl = str(subset / ("opra-pillar-{date:%Y%m%d}." + underlying + ".{kind}.parquet"))
    chain = DatabentoParquet(underlying, tmpl.replace("{kind}", "definition"), tmpl.replace("{kind}", "cbbo-1m"),
                             meta=dict(lake=repr(lake.remote)))
    spot = BarsFile(str(ext["bars_1m"]), label="start", max_age="15min")
    rate = SeriesFile(str(ext["rate"]), units="tbill_discount", days=91)
    divs = ExDateHistory(str(ext["divs"]))
    rows: dict[str, int] = {c: 0 for c in clocks}
    for i, d in enumerate(days, 1):
        progress(f"[{i}/{len(days)}] {d.date()}: building chain ({', '.join(clocks)})")
        for rec in ingest(chain, spot, rate, divs, store_dir, tuple(clocks), [d], underlying):
            rows[rec["clock"]] += int(rec["rows"])
    write_market(store_dir, ext)
    progress(f"done: {len(days)} days")
    return dict(days=[str(d.date()) for d in days], rows=rows, store=str(store_dir))
