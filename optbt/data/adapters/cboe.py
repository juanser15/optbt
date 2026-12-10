"""CBOE option chain files (yearly raw, wide daily, extracted 4-leg) -> canonical chain partitions."""
from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import duckdb

from optbt.data.manifest import file_sha256, write_manifests

ADAPTER_VERSION = "cboe-1"


def _con() -> duckdb.DuckDBPyConnection:
    c = duckdb.connect()
    c.execute("SET enable_progress_bar=false")
    return c


def _select(c: duckdb.DuckDBPyConnection, src: str, rank: int, underlying: str, dedupe: str) -> str:
    cols = {r[0] for r in c.execute(f"DESCRIBE SELECT * FROM read_parquet('{src}')").fetchall()}
    if "root" in cols:
        root, amb = "CAST(root AS VARCHAR)", "FALSE"
    else:
        # files without a root column may mix adjusted roots (SPY7/SPYJ) on the same key: a repeated key is ambiguous
        root = f"'{underlying}'"
        amb = ("FALSE" if dedupe == "legacy_first_row" else
               "count(*) OVER (PARTITION BY quote_datetime, expiration, option_type, strike) > 1")
    return f"""SELECT CAST(quote_datetime AS TIMESTAMP) AS ts, '{underlying}' AS underlying,
        strftime(CAST(expiration AS DATE), '%Y-%m-%d') AS expiry, upper(substr(option_type, 1, 1)) AS type,
        CAST(strike AS DOUBLE) AS strike, {root} AS root, CAST(bid AS DOUBLE) AS bid, CAST(ask AS DOUBLE) AS ask,
        CAST(implied_volatility AS DOUBLE) AS iv, CAST(delta AS DOUBLE) AS delta, CAST(gamma AS DOUBLE) AS gamma,
        CAST(vega AS DOUBLE) AS vega, CAST(theta AS DOUBLE) AS theta, CAST(open_interest AS BIGINT) AS oi,
        CAST(underlying_bid AS DOUBLE) AS spot_bid, CAST(underlying_ask AS DOUBLE) AS spot_ask,
        100.0 AS multiplier, 'vendor' AS iv_source, {rank} AS src_rank, file_row_number AS src_row, {amb} AS ambiguous
        FROM read_parquet('{src}', file_row_number=true)"""


def ingest_cboe(sources: list[str], out_root: str, underlying: str = "SPY",
                clock: Literal["daily", "all"] = "daily", years: list[int] | None = None,
                dedupe: Literal["clean", "legacy_first_row"] = "clean") -> list[dict]:
    """Write out_root/underlying=U/clock=C/year=YYYY/part.parquet; return one manifest per written partition.

    Rules: root == underlying only (adjusted roots such as SPY7 dropped); snapshots after 16:00 dropped;
    duplicate keys keep the earliest source in `sources`; crossed quotes (bid > ask) dropped and counted.
    clock="daily" keeps, per day, the latest snapshot before 16:00 (15:30, or 13:15 on half days).
    `years` limits the write to those partitions (incremental append); other partitions are left untouched.
    dedupe="clean": in files without a root column, a key that repeats is ambiguous (adjusted roots mixed in) and all
    its rows are dropped and counted. dedupe="legacy_first_row" reproduces the 2026-12-10 studies' input (first row
    in file order wins, no root disambiguation); use it only for golden replication, never for research.
    """
    c = _con()
    part_root = Path(out_root) / f"underlying={underlying}" / f"clock={clock}"
    part_root.mkdir(parents=True, exist_ok=True)
    spans = {}
    for s in sources:
        lo, hi = c.execute(f"SELECT year(min(quote_datetime)), year(max(quote_datetime)) FROM read_parquet('{s}')").fetchone()
        spans[s] = (lo, hi)
    all_years = sorted({y for lo, hi in spans.values() for y in range(lo, hi + 1)})
    manifests = []
    for y in all_years if years is None else sorted(years):
        srcs = [s for s in sources if spans[s][0] <= y <= spans[s][1]]
        if not srcs:
            continue
        union = " UNION ALL ".join(_select(c, s, i, underlying, dedupe) for i, s in enumerate(srcs))
        base = f"""WITH u AS ({union}),
            a AS (SELECT * FROM u WHERE year(ts) = {y} AND root = '{underlying}' AND strftime(ts, '%H:%M') <= '16:00'),
            b AS (SELECT * FROM a WHERE NOT ambiguous
                  QUALIFY row_number() OVER (PARTITION BY ts, expiry, type, strike ORDER BY src_rank, src_row) = 1)"""
        if clock == "daily":
            base += """, t AS (SELECT CAST(ts AS DATE) d, max(ts) AS mts FROM b WHERE strftime(ts, '%H:%M') < '16:00' GROUP BY 1),
                b2 AS (SELECT b.* FROM b JOIN t ON b.ts = t.mts)"""
        else:
            base += ", b2 AS (SELECT * FROM b)"
        n_crossed = c.execute(base + " SELECT count(*) FROM b2 WHERE bid > ask").fetchone()[0]
        n_amb = c.execute(base + " SELECT count(*) FROM a WHERE ambiguous").fetchone()[0]
        d = part_root / f"year={y}"
        d.mkdir(parents=True, exist_ok=True)
        out = d / "part.parquet"
        c.execute(f"""COPY ({base} SELECT * EXCLUDE (src_rank, src_row, ambiguous) FROM b2 WHERE bid <= ask
                     ORDER BY ts, expiry, type, strike) TO '{out}' (FORMAT PARQUET)""")
        rows, t0, t1 = c.execute(f"SELECT count(*), min(ts), max(ts) FROM read_parquet('{out}')").fetchone()
        times = [r[0] for r in c.execute(f"SELECT DISTINCT strftime(ts, '%H:%M') FROM read_parquet('{out}') ORDER BY 1").fetchall()]
        sha = hashlib.sha256("".join(file_sha256(s) for s in srcs).encode()).hexdigest()
        manifests.append(dict(year=y, source=srcs, sha256=sha, rows=int(rows), first_ts=str(t0), last_ts=str(t1),
                              snapshot_times=times, dropped_crossed=int(n_crossed), dropped_ambiguous_root=int(n_amb), dedupe=dedupe,
                              adapter_version=ADAPTER_VERSION,
                              created_at=datetime.now(timezone.utc).isoformat(timespec="seconds")))
    write_manifests(part_root, manifests)
    return manifests
