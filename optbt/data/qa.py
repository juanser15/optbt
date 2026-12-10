"""Chain data-quality report (Phase 0 exit): parity residuals, strike monotonicity, time value, ingest drops."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from optbt.data.manifest import read_manifests

TOL = 0.05  # $ per share tolerance for monotonicity and time-value checks


def chain_qa(store, market, ts_list) -> dict:
    """QA over the given snapshots, on the nearest standard monthly expiry with >= 7 days, two-sided quotes only.
    call_monotone_violation_rate: share of adjacent strike pairs where the call mid rises with strike by > TOL
    (puts: falls). negative_time_value_rate: share of quotes whose mid is below intrinsic by > TOL."""
    from optbt.engine.checks import parity_residuals
    pairs_c = bad_c = pairs_p = bad_p = n_q = bad_tv = 0
    for ts in ts_list:
        e = store.nearest_monthly(ts, 7)
        S = market.spot_series.get(pd.Timestamp(ts), np.nan)
        if e is None or not np.isfinite(S):
            continue
        for typ in ("C", "P"):
            q = store.quotes(ts, e, typ)
            if q is None:
                continue
            q = q[q.bid > 0].sort_index()
            mid = ((q.bid + q.ask) / 2).to_numpy()
            d = np.diff(mid)
            if typ == "C":
                pairs_c, bad_c = pairs_c + len(d), bad_c + int((d > TOL).sum())
                intr = np.maximum(S - q.index.values, 0.0)
            else:
                pairs_p, bad_p = pairs_p + len(d), bad_p + int((d < -TOL).sum())
                intr = np.maximum(q.index.values - S, 0.0)
            n_q, bad_tv = n_q + len(mid), bad_tv + int((mid < intr - TOL).sum())
    pr = parity_residuals(store, market, ts_list)
    man = read_manifests(Path(store.root) / f"underlying={store.underlying}" / f"clock={store.clock}")
    return dict(data_version=store.data_version, market_version=market.version, n_snapshots=len(ts_list),
                parity_resid_median=float(pr.median()) if len(pr) else np.nan,
                parity_resid_p95=float(pr.quantile(0.95)) if len(pr) else np.nan,
                call_monotone_violation_rate=bad_c / max(pairs_c, 1),
                put_monotone_violation_rate=bad_p / max(pairs_p, 1),
                negative_time_value_rate=bad_tv / max(n_q, 1),
                dropped_crossed=int(sum(m.get("dropped_crossed", 0) for m in man)),
                dropped_ambiguous_root=int(sum(m.get("dropped_ambiguous_root", 0) for m in man)),
                **{k: market.qa.get(k) for k in ("parity_spot_ts", "parity_overlap_mae", "spot_spread_crossed_ts",
                                                  "spot_spread_fallback_ts", "spot_missing_ts")})
