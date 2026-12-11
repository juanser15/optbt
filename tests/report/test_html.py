import json
import re

import numpy as np
import pandas as pd
import pytest

from optbt.metrics.core import summarize
from optbt.report.html import CDN, PALETTE, render
from optbt.report.runs import Run

DAYS = pd.bdate_range("2020-01-01", periods=600)
REQ = ("cagr", "sharpe", "vol", "max_dd", "trades")


def mk(name, mu=0.0004, sd=0.01, seed=0, start=0, tag="prereg", trades=10):
    d = DAYS[start:]
    a = pd.Series(np.random.default_rng(seed).normal(mu, sd, len(d)), index=d)
    return Run(name, a, pd.Series(0.0001, index=d), trades, tag, {"config_hash": "h" + name[:3]})


def data_block(html: str) -> dict:
    m = re.search(r'<script type="application/json" id="data">(.*?)</script>', html, re.S)
    return json.loads(m.group(1))


def test_refuses_unversioned_and_existing(tmp_path):
    with pytest.raises(ValueError):
        render([mk("A")], tmp_path / "r.html", "t", "c")
    render([mk("A")], tmp_path / "r-v1.html", "t", "c")
    with pytest.raises(FileExistsError):
        render([mk("A")], tmp_path / "r-v1.html", "t", "c")


def test_writes_html_and_csvs_with_all_runs(tmp_path):
    runs = [mk("Alpha", seed=1), mk("Beta", seed=2, start=100, trades=None)]
    out = render(runs, tmp_path / "cmp-v1.html", "Title", "Conclusion here.")
    html = out["html"].read_text()
    assert "Alpha" in html and "Beta" in html and "Conclusion here." in html
    M = pd.read_csv(out["metrics_csv"])
    assert len(M) == 2 and all(c in M.columns for c in REQ)
    ref = summarize(runs[0].acct, runs[0].cash)
    for k in ("cagr", "sharpe", "vol", "max_dd"):
        assert abs(M.loc[0, k] - ref[k]) < 1e-12
    D = pd.read_csv(out["daily_csv"])
    assert {"date", "run", "acct"} <= set(D.columns) and len(D) == 600 + 500
    assert "n/a" in html  # Beta has no trade count
    blk = data_block(html)
    assert blk["runs"][1]["series"]["dates"][0] == str(DAYS[100].date())  # each run from its own start


def test_json_block_is_valid_with_flat_run(tmp_path):
    flat = Run("Flat", pd.Series(0.0, index=DAYS), pd.Series(0.0, index=DAYS), 0, "posthoc", {})
    out = render([flat, mk("A")], tmp_path / "f-v1.html", "t", "c")
    html = out["html"].read_text()
    blk = data_block(html)
    assert "NaN" not in re.search(r'id="data">(.*?)</script>', html, re.S).group(1)
    assert blk["runs"][0]["metrics"]["sharpe"] is None


def test_labels_are_escaped(tmp_path):
    lab = 'A<b>&"Δ"'
    out = render([mk(lab)], tmp_path / "e-v1.html", "t", "c")
    html = out["html"].read_text()
    outside = re.sub(r'<script type="application/json" id="data">.*?</script>', "", html, flags=re.S)
    assert "<b>&" not in outside
    assert data_block(html)["runs"][0]["name"] == lab


def test_more_than_eight_runs_raises(tmp_path):
    with pytest.raises(ValueError):
        render([mk(f"R{i}", seed=i) for i in range(9)], tmp_path / "x-v1.html", "t", "c")


def test_cdn_and_katex_present(tmp_path):
    html = render([mk("A")], tmp_path / "k-v1.html", "t", "c")["html"].read_text()
    assert CDN["plotly"] in html and CDN["katex_js"] in html and "\\sqrt{252}" in html
    assert len(PALETTE) == 8


def test_benchmark_gets_grey_and_first_run_accent(tmp_path):
    runs = [mk("Main", seed=1), mk("SPY", seed=2, tag="benchmark", trades=1)]
    blk = data_block(render(runs, tmp_path / "c-v1.html", "t", "c")["html"].read_text())
    assert blk["runs"][0]["color"] == PALETTE[0] and blk["runs"][1]["color"] == "#3c4043"


def test_definitions_do_not_break_markup(tmp_path):
    html = render([mk("A")], tmp_path / "d-v1.html", "t", "c")["html"].read_text()
    assert "<c_t" not in html and "a_t&lt;c_t" in html
    assert html.index('id="sc"') < html.index("Definitions") < html.index("Method") < html.index("Conclusion")


def test_comment_script_label_cannot_break_data_block(tmp_path):
    lab = "x<!--<script>y"
    html = render([mk(lab)], tmp_path / "s-v1.html", "t", "c")["html"].read_text()
    blk = re.search(r'<script type="application/json" id="data">(.*?)</script>', html, re.S).group(1)
    assert "<" not in blk and json.loads(blk)["runs"][0]["name"] == lab
