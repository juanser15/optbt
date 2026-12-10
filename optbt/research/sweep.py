"""Parameter sweeps over a base Strategy. Grid keys are dotted paths into the spec ("legs.2.qty", "hedge.mode",
"rules.0.add"). Static strategies share the fast path's cached unit aggregates, so weight sweeps are cheap;
path-dependent runs go to a fork process pool when n_jobs > 1."""
from __future__ import annotations

import dataclasses
import warnings
import itertools
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from optbt.engine.loop import run
from optbt.metrics.standard import benchmark, standard

_CTX: dict = {}


def replace_path(obj, path: str, value):
    """Copy of a frozen spec with the field at a dotted path replaced (tuple items by index)."""
    head, _, rest = path.partition(".")
    if isinstance(obj, tuple):
        i = int(head)
        if i < 0:
            raise ValueError(f"tuple index {i} in {path!r}: use a non-negative index (grids are recorded by path)")
        new = replace_path(obj[i], rest, value) if rest else value
        return obj[:i] + (new,) + obj[i + 1:]
    cur = getattr(obj, head)
    new = replace_path(cur, rest, value) if rest else value
    return dataclasses.replace(obj, **{head: new})


def _one(i: int, params: dict) -> dict:
    c = _CTX
    s = c["base"]
    for k, v in params.items():
        s = replace_path(s, k, v)
    res = run(s, c["store"], c["market"], **c["run_kw"])
    r = res.daily.ret.groupby(res.daily.index.normalize()).sum()
    m = standard(r, c["spy"].reindex(r.index), c["cash"].reindex(r.index), res.ledger,
                 hedge_shares=res.extra.get("hedge_shares"), stock_costs=float(res.daily.stk_cost.sum()))
    return dict(i=i, **{k.replace(".", "_"): v for k, v in params.items()}, **m, sum_ret=float(res.daily.ret.sum()),
                config_hash=s.config_hash(), engine=res.meta.get("engine"), skipped_rolls=res.qa["skipped_rolls"])


def sweep(base, grid: dict, store, market, n_jobs: int = 1, sample: int | None = None, seed: int = 0,
          **run_kw) -> pd.DataFrame:
    keys = list(grid)
    combos = [dict(zip(keys, vals)) for vals in itertools.product(*(grid[k] for k in keys))]
    if sample is not None and sample < len(combos):
        pick = np.random.default_rng(seed).choice(len(combos), size=sample, replace=False)
        combos = [combos[j] for j in sorted(pick)]
    spy, cash = benchmark(market, store.calendar.normalize().unique())
    _CTX.update(base=base, store=store, market=market, run_kw=run_kw, spy=spy, cash=cash)
    if base.is_static() or n_jobs <= 1:
        # static strategies share cached unit aggregates: in-process is faster than any pool (a few ms per run)
        rows = [_one(i, p) for i, p in enumerate(combos)]
    if not base.is_static() and n_jobs > 1:
        # fork shares the loaded store copy-on-write (spawn would pickle ~400 MB per worker). Workers only run numpy/
        # pandas code on that copy (no duckdb), so the idle library threads alive at fork time are not touched.
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*multi-threaded, use of fork.*", category=DeprecationWarning)
            with ProcessPoolExecutor(n_jobs, mp_context=mp.get_context("fork")) as ex:
                rows = list(ex.map(_one, range(len(combos)), combos))
    return pd.DataFrame(rows).sort_values("i").drop(columns="i").reset_index(drop=True)
