import pandas as pd
import pytest

from optbt.data.market import MarketData
from optbt.data.store import ChainStore
from optbt.spec.strategy import RollDates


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
