"""Databento OPRA adapter: definitions + cbbo-1m -> canonical chain snapshots (independent of the CBOE path)."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from optbt.data.adapters import databento as db
from optbt.data.contract import CHAIN_COLUMNS, validate_chain

FX = Path(__file__).resolve().parents[1] / "fixtures"
DEF = FX / "databento_spy_20251208_definition.parquet"
Q = FX / "databento_spy_20251208_cbbo1m.parquet"
SPOT = FX / "ext_spy_1min_20251208.csv"
BIL = FX / "ext_bil_1day_2025q4.csv"
BILDIV = FX / "ext_bil_div_hist.json"
SPYDIV = FX / "ext_spy_div_hist.json"
DAY = "2025-12-08"


@pytest.fixture(scope="module")
def defs():
    return db.read_definitions(str(DEF), "SPY")


@pytest.fixture(scope="module")
def quotes(defs):
    return db.read_cbbo(str(Q), defs.instrument_id.values)


@pytest.fixture(scope="module")
def ext():
    return db.ExternalInputs.from_files(str(SPOT), str(BIL), str(BILDIV), str(SPYDIV))


# ---- definitions -----------------------------------------------------------------------------------------------
def test_definitions_decode_osi(defs):
    assert len(defs) == 52 and defs.instrument_id.is_unique
    r = defs.set_index("raw_symbol").loc["SPY   251219C00680000"]
    assert (r.expiry, r.type, r.strike, r.root, r.multiplier) == ("2025-12-19", "C", 680.0, "SPY", 100.0)


def test_definitions_strike_matches_osi_symbol(defs):
    osi = defs.raw_symbol.str[-8:].astype(int) / 1000.0
    assert np.allclose(osi, defs.strike, rtol=0, atol=1e-9)


def test_definitions_reject_unknown_root(tmp_path, defs):
    bad = pd.read_parquet(DEF)
    bad.loc[0, "raw_symbol"] = "SPY1  251219C00680000"
    p = tmp_path / "d.parquet"
    bad.to_parquet(p)
    out = db.read_definitions(str(p), "SPY")
    assert len(out) == 51  # adjusted/non-standard root dropped, never re-mapped


# ---- quotes ----------------------------------------------------------------------------------------------------
def test_cbbo_scale_and_clock(quotes):
    # ts_recv is the END of the minute: first regular-session record is 09:31 ET
    rth = quotes[quotes.ts.dt.strftime("%H:%M") >= "09:31"]
    assert rth.ts.min() == pd.Timestamp(f"{DAY} 09:31")
    assert quotes.ts.dt.tz is None
    ok = rth.dropna(subset=["bid", "ask"])
    assert ok.bid.between(0.01, 100).all() and (ok.bid <= ok.ask).all()


def test_asof_grid_ffill_and_age(quotes):
    grid = pd.DatetimeIndex([pd.Timestamp(f"{DAY} 10:30"), pd.Timestamp(f"{DAY} 15:30")])
    g = db.asof_grid(quotes, grid, max_age_min=30)
    assert set(g.ts) <= set(grid)
    assert (g.quote_age_min >= 0).all() and (g.quote_age_min <= 30).all()
    # the as-of row equals the last raw record at or before the grid time
    iid, t = int(g.instrument_id.iloc[0]), g.ts.iloc[0]
    raw = quotes[(quotes.instrument_id == iid) & (quotes.ts <= t)].iloc[-1]
    row = g[(g.instrument_id == iid) & (g.ts == t)].iloc[0]
    assert (row.bid, row.ask) == (raw.bid, raw.ask)


def test_asof_grid_no_lookahead(quotes):
    grid = pd.DatetimeIndex([pd.Timestamp(f"{DAY} 12:30")])
    base = db.asof_grid(quotes, grid, max_age_min=30)
    pert = quotes.copy()
    late = pert.ts > grid[0]
    pert.loc[late, ["bid", "ask"]] = pert.loc[late, ["bid", "ask"]] * 3.0
    assert base.equals(db.asof_grid(pert, grid, max_age_min=30))


# ---- external inputs (point-in-time) ---------------------------------------------------------------------------
def test_spot_uses_bar_ending_at_ts(ext):
    # 10:30 snapshot -> bar labelled 10:29 (09:30-style minute-start label), close = last price before 10:30
    s = ext.spot(pd.Timestamp(f"{DAY} 10:30"))
    bars = pd.read_csv(SPOT, parse_dates=["datetime"]).set_index("datetime")
    assert s == pytest.approx(bars.loc[pd.Timestamp(f"{DAY} 10:29"), "close"], abs=1e-12)


def test_spot_missing_raises(ext):
    with pytest.raises(KeyError):
        ext.spot(pd.Timestamp("2025-12-09 10:30"))


def test_rate_uses_only_prior_days(ext):
    r = ext.rate(pd.Timestamp(DAY))
    assert 0.02 < r < 0.06
    assert ext.rate_asof(pd.Timestamp(DAY)) < pd.Timestamp(DAY)


def test_dividend_forecast_point_in_time(ext):
    f = ext.div_forecast(pd.Timestamp(DAY), pd.Timestamp("2026-07-01"))
    # Dec-2025 is forecast from Dec-2024 (1.965548), not the realized 1.993 published later
    assert f[0] == (pd.Timestamp("2025-12-19"), pytest.approx(1.965548))
    assert [d.strftime("%m") for d, _ in f] == ["12", "03", "06"]


# ---- snapshots -------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def chain(defs, quotes, ext):
    return db.build_chain(defs, quotes, ext, clock="all")


def test_chain_contract(chain):
    validate_chain(chain)
    assert list(chain.columns[: len(CHAIN_COLUMNS)]) == list(CHAIN_COLUMNS)
    assert sorted(chain.ts.dt.strftime("%H:%M").unique()) == ["10:30", "11:30", "12:30", "13:30", "14:30", "15:30"]
    assert set(chain.iv_source) == {db.IV_SOURCE} and set(chain.spot_source) == {db.SPOT_SOURCE}
    assert chain.oi.isna().all()  # cbbo carries no open interest; never inferred


def test_chain_iv_reprices_mid(chain):
    from optbt.pricing.bs import bs_price
    c = chain.dropna(subset=["iv"])
    T = ((pd.to_datetime(c.expiry) + pd.Timedelta(16, "h") - c.ts).dt.total_seconds() / (365 * 86400)).values
    px = bs_price(c.spot_bid.values, c.strike.values, T, c.iv.values, c.rate.values, c.q.values, c.type.values)
    assert np.allclose(px, (c.bid + c.ask).values / 2, atol=1e-6)
    assert len(c) / len(chain) > 0.95


def test_chain_greeks_sane(chain):
    c = chain.dropna(subset=["iv"])
    assert c.iv.between(0.03, 1.5).all()
    assert (c[c.type == "C"].delta.between(0, 1)).all() and (c[c.type == "P"].delta.between(-1, 0)).all()


def test_parity_qa_small(chain):
    qa = db.parity_qa(chain)
    # auxiliary check only: model forward vs put-call-parity forward, near-the-money, in bps of spot
    assert qa.abs_resid_bps.median() < 15


def test_daily_clock(defs, quotes, ext):
    d = db.build_chain(defs, quotes, ext, clock="daily")
    assert list(d.ts.dt.strftime("%H:%M").unique()) == ["15:30"]


def test_ingest_day_writes_store_and_manifest(tmp_path, ext):
    m = db.ingest_day(str(DEF), str(Q), ext, str(tmp_path), underlying="SPY", clock="all",
                      source_meta={"job_id": "fixture"})
    part = tmp_path / "underlying=SPY" / "clock=all"
    df = pd.read_parquet(part / "year=2025" / "part.parquet")
    validate_chain(df)
    man = json.loads((part / "manifest.json").read_text())
    assert man[0]["year"] == 2025 and man[0]["days"][0]["date"] == DAY
    assert man[0]["days"][0]["source_sha256"]["cbbo"] == db.file_sha256(str(Q))
    assert man[0]["adapter_version"] == db.ADAPTER_VERSION and m["rows"] == len(df)


def test_ingest_is_incremental_and_idempotent(tmp_path, ext):
    db.ingest_day(str(DEF), str(Q), ext, str(tmp_path), clock="all")
    db.ingest_day(str(DEF), str(Q), ext, str(tmp_path), clock="all")
    part = tmp_path / "underlying=SPY" / "clock=all"
    man = json.loads((part / "manifest.json").read_text())
    assert len(man[0]["days"]) == 1
    df = pd.read_parquet(part / "year=2025" / "part.parquet")
    assert not df.duplicated(["ts", "expiry", "type", "strike"]).any()


def test_chainstore_reads_databento_store(tmp_path, ext):
    from optbt.data.store import ChainStore
    db.ingest_day(str(DEF), str(Q), ext, str(tmp_path), clock="all")
    cs = ChainStore(str(tmp_path), clock="all")
    ts = pd.Timestamp(f"{DAY} 15:30")
    assert "2025-12-19" in cs.expiries(ts)
    k = cs.pick(ts, "2025-12-19", "P", -0.30)
    assert k is not None and 670 <= k <= 690


def test_block_build_equals_single_pass(defs, quotes, ext):
    a = db.build_chain(defs, quotes, ext, clock="1m", block_min=10_000)
    b = db.build_chain(defs, quotes, ext, clock="1m", block_min=37)
    pd.testing.assert_frame_equal(a, b)


def test_1m_clock_stays_as_day_files(tmp_path, ext):
    db.ingest_day(str(DEF), str(Q), ext, str(tmp_path), clock="1m")
    part = tmp_path / "underlying=SPY" / "clock=1m"
    assert (part / "_days" / f"date={DAY}.parquet").exists()
    assert not (part / "year=2025").exists()  # minute clock is read per day, never compacted into a year file
    man = json.loads((part / "manifest.json").read_text())
    assert man[0]["days"][0]["rows"] == len(pd.read_parquet(part / "_days" / f"date={DAY}.parquet"))


# ---- DBN extraction (raw journals -> SPY subset Parquet). Integration: needs the real 2025-12-08 files. ----------
RAW = Path("/home/claude/meridium_dbn/raw5")
PILOT = Path("/home/claude/meridium_dbn/pilot")


@pytest.mark.skipif(not (RAW / "opra-pillar-20251208.cbbo-1m.dbn.zst").exists()
                    or not (PILOT / "opra-pillar-20251208.cbbo-1m.parquet").exists(), reason="raw 2025-12-08 not present")
def test_dbn_extract_matches_meridium_parquet(tmp_path):
    d_p, q_p = db.extract_dbn(str(RAW / "opra-pillar-20251208.definition.dbn.zst"),
                              str(RAW / "opra-pillar-20251208.cbbo-1m.dbn.zst"), "SPY", str(tmp_path))
    a_def = db.read_definitions(d_p, "SPY")
    b_def = db.read_definitions(str(PILOT / "opra-pillar-20251208.definition.parquet"), "SPY")
    pd.testing.assert_frame_equal(a_def.sort_values("instrument_id").reset_index(drop=True),
                                  b_def.sort_values("instrument_id").reset_index(drop=True))
    a_q = db.read_cbbo(q_p, a_def.instrument_id.values)
    b_q = db.read_cbbo(str(PILOT / "opra-pillar-20251208.cbbo-1m.parquet"), b_def.instrument_id.values)
    pd.testing.assert_frame_equal(a_q, b_q)
