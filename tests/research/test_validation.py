from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from optbt.data.store import is_monthly
from optbt.engine.checks import check_run
from optbt.research.registry import Registry
from optbt.research.validation import (THRESHOLDS, compare, monthly_expiry_rolls, preregister_validation, replicate,
                                      run_validation)

EXT = Path(__file__).resolve().parents[2] / "store" / "external" / "cboe_indices-v1.parquet"


def test_compare_on_intersection_with_counts():
    idx = pd.bdate_range("2015-01-01", periods=300)
    rng = np.random.default_rng(0)
    r = pd.Series(rng.normal(0, 0.01, 300), index=idx)
    level = 100 * (1 + r).cumprod()
    rep = r.iloc[5:] + rng.normal(0, 0.001, 295)
    rep[pd.Timestamp("2030-01-01")] = 0.0  # a replica-only day
    c = compare(rep, level)
    assert c["n_common"] == 295 and c["n_only_replica"] == 1 and c["n_only_index"] == 4
    assert c["corr_daily"] > 0.95 and c["corr_monthly"] > 0.95 and abs(c["ann_ret_diff"]) < 0.02


def test_monthly_expiry_rolls(daily_store):
    R = monthly_expiry_rolls(daily_store, end="2016-12-31")
    assert all(is_monthly(e) for e in R.expiries)
    d = pd.to_datetime(list(R.dates))
    assert (d.weekday == 4).mean() > 0.9 and d.is_monotonic_increasing
    assert all(pd.Timestamp(e) > pd.Timestamp(x) + pd.Timedelta(20, "D") for x, e in zip(R.dates, R.expiries))


@pytest.mark.parametrize("name", ["PUT", "BXM", "BXMD", "PPUT"])
def test_replicas_run_clean(name, daily_store, legacy_market):
    r, res = replicate(name, daily_store, legacy_market)
    assert check_run(res) == [] and r.notna().all() and res.qa["skipped_rolls"] <= 3


def test_validation_is_preregistered_and_recorded(daily_store, legacy_market, tmp_path, monkeypatch):
    if not EXT.exists():
        pytest.skip("run tools/fetch_cboe_indices.py first")
    import optbt.engine.loop as loop
    monkeypatch.setattr(loop, "code_version", lambda: "abc1234")
    reg = Registry(tmp_path / "reg.jsonl")
    with pytest.raises(KeyError, match="preregist"):
        run_validation(daily_store, legacy_market, reg, pd.read_parquet(EXT), version="vT")
    preregister_validation(reg, daily_store, legacy_market, version="vT")
    out = run_validation(daily_store, legacy_market, reg, pd.read_parquet(EXT), version="vT")
    done = reg.table().query("status == 'done'").set_index("name")
    assert all(done.loc[f"cboe_{n}-vT", "passed"] == out.loc[n, "passed"] for n in out.index)
    assert set(out.index) == set(THRESHOLDS)
    t = reg.table()
    assert (t.groupby("name").status.apply(set) == {"pending", "done"}).all()
    assert out.passed.isin([True, False]).all()
