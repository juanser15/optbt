"""Precision/recall of detected events vs a ground-truth earnings calendar (CSV: Earnings Date, ticker).
Ground-truth event day = report date if after 12:00 ET (after close), else the previous session (pre-open).
A detection matches if it lands on the true event day (+-1 session reported separately)."""
import sys
import numpy as np, pandas as pd
E = pd.read_parquet(sys.argv[1]); G = pd.read_csv(sys.argv[2])
A = pd.concat([pd.read_parquet(f, columns=["day"]) for f in sorted(__import__("glob").glob(sys.argv[3] + "/atmiv_*.parquet"))])
sessions = np.sort(A.day.unique())
months = set(pd.DatetimeIndex(sessions).to_period("M"))
G["ts"] = pd.to_datetime(G["Earnings Date"], utc=True).dt.tz_convert("America/New_York")
G["d"] = G.ts.dt.tz_localize(None).dt.normalize()
def ev_day(r):
    i = np.searchsorted(sessions, np.datetime64(r.d))
    if r.ts.hour >= 12:
        return sessions[i] if i < len(sessions) and sessions[i] == np.datetime64(r.d) else pd.NaT
    return sessions[i - 1] if i > 0 else pd.NaT
G["true_day"] = G.apply(ev_day, axis=1)
G = G.dropna(subset=["true_day"])
G = G[pd.DatetimeIndex(G.true_day).to_period("M").isin(months) & (G.true_day > sessions[0]) & (G.true_day < sessions[-2])]
G = G.rename(columns={"ticker": "root"})
roots = set(G.root)
D = E[E.root.isin(roots) & pd.DatetimeIndex(E.event_day).to_period("M").isin(months)]
pos = {d: i for i, d in enumerate(sessions)}
gt = {(r.root, pos[np.datetime64(r.true_day)]) for r in G.itertuples()}
det = [(r.root, pos[np.datetime64(r.event_day)]) for r in D.itertuples()]
exact = sum((x in gt) for x in det); near = sum(any((x[0], x[1] + k) in gt for k in (-1, 0, 1)) for x in det)
rec = sum(any((g[0], g[1] + k) in set(det) for k in (0,)) for g in gt)
print(f"truth {len(gt)}  detected {len(det)}  precision exact {exact/len(det):.2f} (+-1 {near/len(det):.2f})  recall exact {rec/len(gt):.2f}")
