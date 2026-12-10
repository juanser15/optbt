"""Walk-forward selection among candidate strategies.

Each candidate is run once over the whole period; runs are causal, so its daily returns before a date do not depend
on data after it. For each test window the candidate with the best metric on the preceding fit window is chosen and
its returns in the test window are stitched into the out-of-sample series (flat days count as 0 there). Switching is
approximated by stitching returns (no extra switch trades). Fit metrics use only days with a position held into
them (RunResult.extra["in_position"]); a candidate with fewer than min_fit_days such days in a fit window is
excluded."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from optbt.engine.loop import run


def _sharpe(r: pd.Series) -> float:
    return float(r.mean() / r.std() * np.sqrt(252)) if r.std() > 0 else np.nan


METRICS = {"sharpe": _sharpe, "ann_ret": lambda r: float(r.mean() * 252)}


@dataclass
class WalkForward:
    choices: pd.DataFrame
    oos: pd.Series
    returns: pd.DataFrame
    held: pd.DataFrame       # per day: a position was held into it


def walk_forward(candidates: dict, store, market, fit_years: int = 3, test_years: int = 1, metric="sharpe",
                 start=None, min_fit_days: int = 126, **run_kw) -> WalkForward:
    f = METRICS[metric] if isinstance(metric, str) else metric
    R, H = {}, {}
    for name, s in candidates.items():
        res = run(s, store, market, **run_kw)
        R[name] = res.daily.ret.groupby(res.daily.index.normalize()).sum()
        H[name] = res.extra["in_position"].groupby(res.extra["in_position"].index.normalize()).any()
    days = store.calendar.normalize().unique()
    ret = pd.DataFrame(R).reindex(days)  # NaN before a candidate's first position
    held = pd.DataFrame({n: h.reindex(days, fill_value=False).astype(bool) for n, h in H.items()})
    scored = ret.where(held)
    first = pd.Timestamp(start) if start else days[0]
    y = first.year + fit_years
    rows, parts = [], []
    while pd.Timestamp(f"{y}-01-01") <= days[-1]:
        t0, t1 = pd.Timestamp(f"{y}-01-01"), pd.Timestamp(f"{y + test_years}-01-01")
        fit = scored[(scored.index >= pd.Timestamp(f"{y - fit_years}-01-01")) & (scored.index < t0)]
        scores = {n: (f(fit[n].dropna()) if fit[n].notna().sum() >= min_fit_days else np.nan) for n in ret.columns}
        ok = {n: v for n, v in scores.items() if np.isfinite(v)}
        chosen = max(ok, key=ok.get) if ok else None
        rows.append(dict(test_start=t0, test_end=t1, chosen=chosen, **{f"fit_{n}": v for n, v in scores.items()}))
        if chosen is not None:
            parts.append(ret.loc[(ret.index >= t0) & (ret.index < t1), chosen].fillna(0.0))
        y += test_years
    oos = pd.concat(parts).sort_index() if parts else pd.Series(dtype=float)
    return WalkForward(pd.DataFrame(rows), oos.rename("oos"), ret, held)
