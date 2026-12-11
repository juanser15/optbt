import json

import numpy as np
import pandas as pd

from optbt import cli

DAYS = pd.bdate_range("2021-01-04", periods=300)


class FakeMarket:
    close_series = pd.Series(np.linspace(100, 130, len(DAYS)), index=DAYS)
    dividends = pd.Series(0.0, index=DAYS)
    rate_series = pd.Series(0.02, index=DAYS)


def test_cli_report_end_to_end(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "_market_factory", lambda store: FakeMarket())
    run_dir = tmp_path / "p10-v1"
    run_dir.mkdir()
    rng = np.random.default_rng(0)
    pd.DataFrame({"ret": rng.normal(0, 0.003, 300)}, index=DAYS + pd.Timedelta(hours=15, minutes=30)).to_parquet(
        run_dir / "daily.parquet")
    (run_dir / "metrics.json").write_text(json.dumps({"n_option_trades": 40, "n_stock_trades": 0}))
    acc = tmp_path / "accounts.parquet"
    pd.DataFrame({"X:options": 100 * np.cumprod(1 + rng.normal(0.0003, 0.01, 300))}, index=DAYS).to_parquet(acc)
    tj = tmp_path / "trades.json"
    tj.write_text(json.dumps({"Opt X": 77}))
    cf = tmp_path / "concl.txt"
    cf.write_text("It works.")
    out = tmp_path / "reports" / "cmp-v1.html"
    argv = ["report", str(run_dir), f"{acc}:X:options=Opt X", "--out", str(out), "--title", "Cmp",
            "--conclusion-file", str(cf), "--trades-json", str(tj)]
    assert cli.main(argv) == 0
    html = out.read_text()
    assert "p10-v1" in html and "Opt X" in html and "SPY" in html and "It works." in html
    M = pd.read_csv(tmp_path / "reports" / "cmp-v1-metrics.csv")
    assert list(M.name) == ["p10-v1", "Opt X", "SPY"] and list(M.trades) == [40, 77, 1]
    assert M.beta.notna().all()
    assert cli.main(argv) == 2  # never overwrite


def test_cli_uses_per_column_tags_from_meta(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "_market_factory", lambda store: FakeMarket())
    d = tmp_path / "sig-v1"
    d.mkdir()
    pd.DataFrame({"A": np.full(300, 1e-4), "B": np.random.default_rng(1).normal(0, 1e-3, 300)}, index=DAYS).to_parquet(
        d / "returns.parquet")
    (d / "meta.json").write_text(json.dumps({"tag": "export", "tags": {"A": "prereg", "B": "posthoc"}}))
    out = tmp_path / "t-v1.html"
    assert cli.main(["report", f"{d}/returns.parquet:A", f"{d}/returns.parquet:B", "--out", str(out), "--title", "T",
                     "--no-spy"]) == 0
    assert list(pd.read_csv(tmp_path / "t-v1-metrics.csv").tag) == ["prereg", "posthoc"]
