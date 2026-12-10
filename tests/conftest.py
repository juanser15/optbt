import json
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
SPYTH = Path("/home/claude/spyth")
STORE = ROOT / "store"  # built by tools/ingest.py from SPYTH sources (git-ignored)


@pytest.fixture(scope="session")
def golden() -> dict:
    return json.loads((ROOT / "tests" / "golden" / "golden_v1.json").read_text())


@pytest.fixture(scope="session")
def spyth_root() -> Path:
    if not SPYTH.exists():
        pytest.skip(f"source data not present at {SPYTH}")
    return SPYTH


@pytest.fixture(scope="session")
def store_root() -> Path:
    if not (STORE / "underlying=SPY").exists():
        pytest.skip(f"chain store not built at {STORE}; run tools/ingest.py")
    return STORE


from optbt.data.market import MarketData  # noqa: E402
from optbt.data.store import ChainStore  # noqa: E402
from optbt.spec.strategy import RollDates  # noqa: E402


@pytest.fixture(scope="session")
def daily_store(store_root, tmp_path_factory):
    return ChainStore(str(store_root), clock="daily", cache_dir=str(tmp_path_factory.mktemp("series_cache")))


@pytest.fixture(scope="session")
def legacy_market(store_root, spyth_root):
    """MarketData whose Jan-Apr 2023 spot is the studies' parity series (unrecoverable algorithm), fed as external."""
    sn = pd.read_parquet(spyth_root / "snapshots.parquet")
    sn.index = pd.to_datetime(sn.index)
    par = sn[sn.is_daily & (sn.spot_source == "parity")].S
    return MarketData(str(store_root), clock="daily", spot_override=par, override_source="parity_legacy")


@pytest.fixture(scope="session")
def rolls(spyth_root):
    return RollDates.from_csv(str(spyth_root / "rolls.csv"))
