import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from optbt.data.adapters.cboe import ingest_cboe
from optbt.data.contract import CHAIN_COLUMNS, validate_chain
from optbt.data.manifest import data_version

FIX = Path(__file__).resolve().parents[1] / "fixtures" / "cboe_2015-11-25_27.parquet"


def _read(out: Path, clock: str) -> pd.DataFrame:
    return pd.read_parquet(out / "underlying=SPY" / f"clock={clock}" / "year=2015" / "part.parquet")


def test_daily_clock_picks_1530_or_last_regular(tmp_path):
    ingest_cboe([str(FIX)], str(tmp_path), clock="daily")
    df = _read(tmp_path, "daily")
    times = df.groupby(df.ts.dt.date).ts.unique()
    assert len(times) == 2
    assert [len(t) for t in times] == [1, 1]
    assert [pd.Timestamp(t[0]).strftime("%H:%M") for t in times] == ["15:30", "13:15"]


def test_all_clock_drops_post_close(tmp_path):
    ingest_cboe([str(FIX)], str(tmp_path), clock="all")
    df = _read(tmp_path, "all")
    assert df.ts.dt.strftime("%H:%M").max() <= "16:00"
    assert df.ts.dt.normalize().nunique() == 2


def test_root_filter(tmp_path):
    ingest_cboe([str(FIX)], str(tmp_path), clock="all")
    df = _read(tmp_path, "all")
    assert set(df.root) == {"SPY"}
    assert list(df.columns[: len(CHAIN_COLUMNS)]) == list(CHAIN_COLUMNS)


def test_manifest_stable(tmp_path):
    m1 = ingest_cboe([str(FIX)], str(tmp_path / "a"), clock="daily")
    m2 = ingest_cboe([str(FIX)], str(tmp_path / "b"), clock="daily")
    assert data_version(m1) == data_version(m2)
    assert data_version(m1) == data_version([dict(m1[0], created_at="2000-01-01T00:00:00+00:00")])
    assert m1[0]["rows"] > 0 and m1[0]["snapshot_times"] == ["13:15", "15:30"]
    mod = tmp_path / "mod.parquet"
    shutil.copy(FIX, mod)
    raw = bytearray(mod.read_bytes())
    raw[-10] ^= 0x01  # footer metadata byte: file still identifiable, content hash differs
    mod.write_bytes(bytes(raw))
    m3 = [dict(m1[0], sha256=__import__("hashlib").sha256(mod.read_bytes()).hexdigest())]
    assert data_version(m3) != data_version(m1)


def _chain(**kw) -> pd.DataFrame:
    row = dict(ts=pd.Timestamp("2015-11-25 15:30"), underlying="SPY", expiry="2015-12-19", type="P", strike=200.0,
               root="SPY", bid=1.0, ask=1.1, iv=0.2, delta=-0.3, gamma=0.01, vega=0.2, theta=-0.05, oi=10,
               spot_bid=209.0, spot_ask=209.02)
    row.update(kw)
    return pd.DataFrame([row])


def test_validate_rejects_crossed_quote():
    validate_chain(_chain())
    with pytest.raises(ValueError, match="bid > ask"):
        validate_chain(_chain(bid=1.2, ask=1.1))


def test_validate_rejects_missing_and_duplicates():
    with pytest.raises(ValueError, match="missing"):
        validate_chain(_chain().drop(columns=["iv"]))
    with pytest.raises(ValueError, match="duplicate"):
        validate_chain(pd.concat([_chain(), _chain()]))


def _rootless(path: Path, rows: list[tuple]) -> str:
    """Extracted-style file (no root column): rows of (time, bid, ask) on one key."""
    df = pd.DataFrame([dict(quote_datetime=pd.Timestamp(t), expiration=pd.Timestamp("2013-10-19"), strike=181.0,
                            option_type="C", bid=b, ask=a, underlying_bid=165.0, underlying_ask=165.01,
                            implied_volatility=0.2, delta=0.1, gamma=0.01, vega=0.1, theta=-0.01, open_interest=1,
                            trade_date=pd.Timestamp(t).normalize()) for t, b, a in rows])
    df.to_parquet(path)
    return str(path)


def test_ambiguous_rootless_rows_dropped(tmp_path):
    # the same key twice in a file without a root column = an adjusted root (SPY7/SPYJ) mixed in
    src = _rootless(tmp_path / "p2.parquet", [("2013-08-22 15:30", 0.0, 4.6), ("2013-08-22 15:30", 0.04, 0.05),
                                             ("2013-08-23 15:30", 0.03, 0.04)])
    m = ingest_cboe([src], str(tmp_path / "s"), clock="all")
    df = pd.read_parquet(tmp_path / "s/underlying=SPY/clock=all/year=2013/part.parquet")
    assert list(df.ts.dt.strftime("%m-%d")) == ["08-23"]
    assert m[0]["dropped_ambiguous_root"] == 2


def test_legacy_first_row_keeps_file_order(tmp_path):
    src = _rootless(tmp_path / "p2.parquet", [("2013-08-22 15:30", 0.0, 4.6), ("2013-08-22 15:30", 0.04, 0.05)])
    ingest_cboe([src], str(tmp_path / "s"), clock="all", dedupe="legacy_first_row")
    df = pd.read_parquet(tmp_path / "s/underlying=SPY/clock=all/year=2013/part.parquet")
    assert len(df) == 1 and df.ask.iloc[0] == 4.6
