import pandas as pd
import pytest

from optbt.intraday.data import MinuteStore


def test_reserved_sessions_are_hidden_and_refused(tmp_path):
    (tmp_path / "SPY").mkdir()
    for d in ("20260903", "20260904"):
        (tmp_path / "SPY" / f"q_{d}.parquet").touch()
    (tmp_path / "RESERVED.json").write_text('{"from": "2026-09-04"}')
    s = MinuteStore(tmp_path, tmp_path)
    assert s.days("SPY") == [pd.Timestamp("2026-09-03")]
    with pytest.raises(PermissionError):
        s.session("SPY", "2026-09-04")
    assert len(MinuteStore(tmp_path, tmp_path, open_reserved=True).days("SPY")) == 2
