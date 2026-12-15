import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from cboe_index_replica import compare, first_quarterly_opex  # noqa: E402


def test_compare_compounds_replica_across_days_missing_in_official():
    d = pd.bdate_range("2020-01-01", periods=5)
    rep = pd.Series(0.01, index=d)
    off = pd.Series([0.01, 0.0201, 0.01], index=d[[1, 3, 4]])      # official skips d[2]
    c, j = compare(rep, off)
    assert j.loc[d[3], "rep"] == pytest.approx(1.01 ** 2 - 1)        # d[2] and d[3] compounded, not dropped
    assert c["n_days"] == 2   # first official date has no prior official date inside the window


def test_first_quarterly_opex():
    assert first_quarterly_opex("2013-04-19") == pd.Timestamp("2013-06-21")
    assert first_quarterly_opex("2013-06-21") == pd.Timestamp("2013-06-21")
