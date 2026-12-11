"""One self-contained HTML report (Plotly + KaTeX from jsdelivr) and two CSVs for N runs side by side.

render(runs, out, title, conclusion) writes:
  <stem>-vN.html           KPI cards (runs[0]), equity / drawdown / calendar-year / rolling Sharpe charts, sortable
                           scorecard, KaTeX definitions, method, conclusion
  <stem>-vN-metrics.csv    one row per run (summarize() + tag + name)
  <stem>-vN-daily.csv      long format: date, run, acct, equity, drawdown
Never overwrites; the name must carry -vN. runs[0] takes the accent colour, a run tagged `benchmark` dark grey,
the rest a fixed categorical order (at most 8 runs)."""
from __future__ import annotations

import html as H
import json
import math
import re
from pathlib import Path
from string import Template

import numpy as np
import pandas as pd

from optbt.metrics.core import annual_returns, drawdown, equity, rolling_sharpe, summarize
from optbt.report.runs import Run

PALETTE = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")  # dataviz reference order, validated
BENCH = "#3c4043"
CDN = {"plotly": "https://cdn.jsdelivr.net/npm/plotly.js-dist-min@2.35.2/plotly.min.js",
       "katex_css": "https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css",
       "katex_js": "https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js",
       "katex_auto": "https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/contrib/auto-render.min.js"}
TEMPLATE = Path(__file__).with_name("template.html")
MAX_POINTS = 5000

COLS = [("cagr", "CAGR", "pct"), ("sharpe", "Sharpe", "f2"), ("vol", "Vol", "pct"), ("max_dd", "Max DD", "pct"),
        ("trades", "Trades", "int"), ("sortino", "Sortino", "f2"), ("calmar", "Calmar", "f2"),
        ("max_dd_days", "DD days", "int"), ("worst_month", "Worst month", "pct"),
        ("pct_pos_months", "Months > 0", "pct0"), ("beta", "Beta", "f2"), ("start", "Start", "date"),
        ("end", "End", "date")]

DEFS = [("CAGR", r"\mathrm{CAGR}=E_T^{\,365.25/\text{days}}-1,\quad E_t=\prod_{s\le t}(1+a_s)"),
        ("Vol", r"\sigma=\mathrm{sd}(a_t)\,\sqrt{252}"),
        ("Sharpe", r"\mathrm{SR}=\frac{\overline{a_t-c_t}}{\mathrm{sd}(a_t)}\,\sqrt{252}"),
        ("Sortino", r"\frac{\overline{a_t-c_t}}{\sqrt{\tfrac{1}{n-1}\sum_{a_t<c_t}(a_t-c_t)^2}}\,\sqrt{252}"),
        ("Max DD", r"\min_t\Big(\frac{E_t}{\max_{s\le t}E_s}-1\Big)"),
        ("Calmar", r"\frac{\mathrm{CAGR}}{|\mathrm{Max\ DD}|}")]


def _fin(x):
    if x is None:
        return None
    if isinstance(x, (pd.Timestamp,)):
        return str(x.date())
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        return float(x) if math.isfinite(x) else None
    return x


def _fmt(v, kind) -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "n/a"
    return {"pct": lambda: f"{v:.1%}", "pct0": lambda: f"{v:.0%}", "f2": lambda: f"{v:.2f}",
            "int": lambda: f"{int(v):,}", "date": lambda: str(pd.Timestamp(v).date())}[kind]()


def _check_out(out) -> Path:
    p = Path(out)
    if not re.search(r"-v\d+\.html$", p.name):
        raise ValueError(f"report name must end in -vN.html, got {p.name!r}")
    stem = p.with_suffix("")
    for q in (p, Path(f"{stem}-metrics.csv"), Path(f"{stem}-daily.csv")):
        if q.exists():
            raise FileExistsError(f"{q} exists: pick the next version, reports are never overwritten")
    return p


def _colors(runs) -> list[str]:
    out, k = [], 1
    for i, r in enumerate(runs):
        if r.tag == "benchmark":
            out.append(BENCH)
        elif i == 0:
            out.append(PALETTE[0])
        else:
            out.append(PALETTE[k % len(PALETTE)])
            k += 1
    return out


def _thin(s: pd.Series) -> pd.Series:
    return s if len(s) <= MAX_POINTS else s.resample("W-FRI").last().dropna()


def render(runs: list[Run], out, title: str, conclusion: str, method: str = "", spy: pd.Series | None = None) -> dict:
    if not runs:
        raise ValueError("no runs")
    if len(runs) > 8:
        raise ValueError(f"{len(runs)} runs: at most 8 per report (fold the rest into another report)")
    p = _check_out(out)
    colors = _colors(runs)
    mets, blocks, daily = [], [], []
    for i, r in enumerate(runs):
        m = summarize(r.acct, r.cash, spy=spy, trades=r.trades)
        mets.append(dict(name=r.name, tag=r.tag, **m))
        eq = equity(r.acct)
        dd = drawdown(eq)
        rs = rolling_sharpe(r.acct, r.cash)
        ann = annual_returns(r.acct)
        e2, d2, s2 = _thin(eq), _thin(dd), _thin(rs)
        blocks.append(dict(name=r.name, tag=r.tag, color=colors[i], idx=i,
                           metrics={k: _fin(v) for k, v in m.items()},
                           series=dict(dates=[str(d.date()) for d in e2.index],
                                       equity=[_fin(x) for x in e2], drawdown=[_fin(x) for x in d2.reindex(e2.index)],
                                       rolling_sharpe=[_fin(x) for x in s2.reindex(e2.index)]),
                           years=[int(y) for y in ann.index], annual=[_fin(x) for x in ann]))
        daily.append(pd.DataFrame({"date": eq.index.date, "run": r.name, "acct": r.acct.to_numpy(),
                                   "equity": eq.to_numpy(), "drawdown": dd.to_numpy()}))
    M = pd.DataFrame(mets)
    m0 = mets[0]
    kpis = "".join(f'<div class="kpi"><div class="l">{lab}</div><div class="v">{_fmt(m0[k], kind)}</div>'
                   f'<div class="n">{H.escape(runs[0].name)}</div></div>'
                   for k, lab, kind in COLS[:5])
    head = "<th>Run</th><th>Tag</th>" + "".join(f"<th>{lab}</th>" for _, lab, _ in COLS)
    rows = []
    for r, m, c in zip(runs, mets, colors):
        cells = "".join(f'<td data-v="{H.escape(str(_fin(m[k])) if _fin(m[k]) is not None else "")}">{_fmt(m[k], kind)}</td>'
                        for k, _, kind in COLS)
        rows.append(f'<tr><td data-v="{H.escape(r.name)}"><span class="sw" style="background:{c}"></span>'
                    f'{H.escape(r.name)}</td><td data-v="{r.tag}">{r.tag}</td>{cells}</tr>')
    defs = "".join(f"<div><b>{n}</b> $$ {H.escape(t)} $$</div>" for n, t in DEFS)
    defs += ("<div style='grid-column:1/-1'>\\(a_t\\) daily account return, \\(c_t\\) daily T-bill return, "
             "\\(E_t\\) equity. Snapshot-stamped returns are summed per calendar day first.</div>")
    prov = "".join(f"<li><b>{H.escape(r.name)}</b> ({r.tag}): "
                   + H.escape(", ".join(f"{k}={v}" for k, v in r.meta.items()
                                        if k in ("config_hash", "code_version", "data_version", "source", "column")))
                   + "</li>" for r in runs)
    start = min(m["start"] for m in mets).date()
    end = max(m["end"] for m in mets).date()
    data = json.dumps({"runs": blocks}, allow_nan=False, ensure_ascii=False).replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    page = Template(TEMPLATE.read_text()).substitute(
        title=H.escape(title), subtitle=H.escape(f"{len(runs)} runs · {start} to {end} · daily account returns, "
                                                 f"idle cash in T-bills"),
        kpis=kpis, sc_head=head, sc_rows="".join(rows), defs=defs,
        method=(f"<p>{H.escape(method)}</p>" if method else "") + f"<ul>{prov}</ul>",
        conclusion=H.escape(conclusion), footer=H.escape(f"{p.name} · optbt report"), data=data, **CDN)
    p.parent.mkdir(parents=True, exist_ok=True)
    stem = p.with_suffix("")
    mc, dc = Path(f"{stem}-metrics.csv"), Path(f"{stem}-daily.csv")
    p.write_text(page, encoding="utf-8")
    M.to_csv(mc, index=False)
    pd.concat(daily, ignore_index=True).to_csv(dc, index=False)
    return {"html": p, "metrics_csv": mc, "daily_csv": dc, "metrics": M}
