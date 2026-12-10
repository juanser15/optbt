import json
from pathlib import Path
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
