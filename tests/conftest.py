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


@pytest.fixture(scope="session")
def legacy_div_adjust():
    import numpy as np

    def legacy_div_sign_adjust(res, market) -> float:
        """The 2026-12-10 hedged studies charged dividends with the wrong sign (-h*div). Return the sum_ret the engine
        must drop to land on those studies: 2 * sum(h_prev * div) / notional over ex-date snapshots."""
        h = res.extra["hedge_shares"]
        hp = h.shift(1).fillna(0.0)
        days = h.index.normalize().values
        adj = 0.0
        for d, a in market.dividends.items():
            k = np.searchsorted(days, np.datetime64(d))
            if k < len(h):
                adj += 2.0 * hp.iloc[k] * a / res.daily.notional.iloc[k]
        return adj

    return legacy_div_sign_adjust
