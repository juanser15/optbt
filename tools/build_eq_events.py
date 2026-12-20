"""Earnings events detected from the options themselves (no external calendar).

    python tools/build_eq_events.py PREP_DIR OUT_DIR

Step 1 (per month): ATM straddle per (day, root, expiry): strike nearest the parity forward among strikes with both
legs traded that day (within 5% of F); IV from the straddle close (Black-76, D=1), T = trading days to expiry / 252
(close-to-close convention). Written to OUT_DIR/atmiv_YYYY-MM.parquet.
Step 2: crush c(d) = IV(d+1, e) / IV(d, e) on the front expiry e that has >= 2 trading days left at d. An event at
close d (announcement between close d and close d+1: after-close on d or pre-open on d+1) is a local minimum of c
with c <= 0.80 and no smaller c within +-25 sessions. Written to OUT_DIR/events.parquet with the day-d front IV,
the crush and the forward move d -> d+1."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

HOLI = pd.to_datetime([  # NYSE full-day holidays 2013-2021 (weekday ones)
    "2013-01-01", "2013-01-21", "2013-02-18", "2013-03-29", "2013-05-27", "2013-07-04", "2013-09-02", "2013-11-28",
    "2013-12-25", "2014-01-01", "2014-01-20", "2014-02-17", "2014-04-18", "2014-05-26", "2014-07-04", "2014-09-01",
    "2014-11-27", "2014-12-25", "2015-01-01", "2015-01-19", "2015-02-16", "2015-04-03", "2015-05-25", "2015-07-03",
    "2015-09-07", "2015-11-26", "2015-12-25", "2016-01-01", "2016-01-18", "2016-02-15", "2016-03-25", "2016-05-30",
    "2016-07-04", "2016-09-05", "2016-11-24", "2016-12-26", "2017-01-02", "2017-01-16", "2017-02-20", "2017-04-14",
    "2017-05-29", "2017-07-04", "2017-09-04", "2017-11-23", "2017-12-25", "2018-01-01", "2018-01-15", "2018-02-19",
    "2018-03-30", "2018-05-28", "2018-07-04", "2018-09-03", "2018-11-22", "2018-12-05", "2018-12-25", "2019-01-01",
    "2019-01-21", "2019-02-18", "2019-04-19", "2019-05-27", "2019-07-04", "2019-09-02", "2019-11-28", "2019-12-25",
    "2020-01-01", "2020-01-20", "2020-02-17", "2020-04-10", "2020-05-25", "2020-07-03", "2020-09-07", "2020-11-26",
    "2020-12-25", "2021-01-01", "2021-01-18", "2021-02-15", "2021-04-02", "2021-05-31", "2021-07-05", "2021-09-06",
    "2021-11-25", "2021-12-24"]).values.astype("datetime64[D]")


def tdays(day, expiry):
    """trading sessions after `day` up to and including the expiry's last session (Saturday expiries -> Friday)."""
    e = expiry.values.astype("datetime64[D]")
    e = np.where(pd.DatetimeIndex(expiry).dayofweek == 5, e - np.timedelta64(1, "D"), e)
    return np.busday_count(day.values.astype("datetime64[D]") + np.timedelta64(1, "D"), e + np.timedelta64(1, "D"),
                           holidays=HOLI)


def straddle_iv(px, F, K, T):
    lo, hi = np.full(len(px), 1e-3), np.full(len(px), 8.0)
    sq = np.sqrt(T)
    for _ in range(50):
        s = 0.5 * (lo + hi)
        d1 = (np.log(F / K) + 0.5 * s * s * T) / (s * sq)
        d2 = d1 - s * sq
        c = F * norm.cdf(d1) - K * norm.cdf(d2)
        v = 2 * c - F + K
        hi = np.where(v > px, s, hi)
        lo = np.where(v > px, lo, s)
    ok = (px > np.abs(F - K)) & (T > 0)
    return np.where(ok, 0.5 * (lo + hi), np.nan)


def atm_month(a: pd.DataFrame) -> pd.DataFrame:
    t = a[(a.volume > 0) & (a.ref > 0)]
    c = t[t.type == "C"][["day", "root", "expiry", "strike", "ref", "F"]].rename(columns={"ref": "C"})
    p = t[t.type == "P"][["day", "root", "expiry", "strike", "ref"]].rename(columns={"ref": "P"})
    m = c.merge(p, on=["day", "root", "expiry", "strike"])
    m["dist"] = (m.strike / m.F - 1).abs()
    m = m[m.dist <= 0.05].sort_values("dist").groupby(["day", "root", "expiry"]).head(1).copy()
    m["td"] = tdays(m.day, m.expiry)
    m = m[m.td >= 1]
    m["straddle"] = m.C + m.P
    m["iv"] = straddle_iv(m.straddle.to_numpy(), m.F.to_numpy(), m.strike.to_numpy(), m.td.to_numpy() / 252)
    return m[["day", "root", "expiry", "td", "F", "strike", "straddle", "iv"]].rename(columns={"strike": "K"})


def detect(A: pd.DataFrame, crush_max=0.80, elev_min=1.20, sep=40) -> pd.DataFrame:
    """Event at close d (announcement after close d or before open d+1):
    - elevation: IV of the nearest expiry (>= 1 trading day) / IV of the expiry nearest 21 trading days >= elev_min;
    - crush: IV(d+1, e) / IV(d, e) <= crush_max on e = first expiry with >= 2 trading days left at d;
    - the lowest crush per root within +-sep sessions.
    Thresholds set on detection accuracy only (vs a 70-ticker earnings calendar): precision 0.83, recall 0.58 on
    exact day while months were still missing; returns were not looked at."""
    A = A.dropna(subset=["iv"]).sort_values(["root", "day", "td"])
    sessions = np.sort(A.day.unique())
    nxt = dict(zip(sessions[:-1], sessions[1:]))
    f1 = A[A.td >= 1].groupby(["root", "day"]).head(1)[["root", "day", "iv"]].rename(columns={"iv": "iv_f1"})
    e = A[A.td >= 2].groupby(["root", "day"]).head(1)[["root", "day", "expiry", "td", "iv", "F"]]
    b = A[(A.td >= 10) & (A.td <= 45)].copy()
    b["dd"] = (b.td - 21).abs()
    b = b.sort_values("dd").groupby(["root", "day"]).head(1)[["root", "day", "iv"]].rename(columns={"iv": "iv30"})
    f = e.merge(f1, on=["root", "day"]).merge(b, on=["root", "day"])
    f["nday"] = f.day.map(nxt)
    f = f.dropna(subset=["nday"])
    f = f.merge(A[["root", "day", "expiry", "iv", "F"]].rename(columns={"day": "nday", "iv": "iv_n", "F": "F_n"}),
                on=["root", "nday", "expiry"])
    f["crush"] = f.iv_n / f.iv
    f["elev"] = f.iv_f1 / f.iv30
    f["move"] = f.F_n / f.F - 1
    c = f[(f.crush <= crush_max) & (f.elev >= elev_min)]
    pos = {d: i for i, d in enumerate(sessions)}
    out = []
    for root, g in c.groupby("root", sort=False):
        taken = []
        for r in g.sort_values("crush").itertuples(index=False):
            p = pos[np.datetime64(r.day)]
            if all(abs(p - q) > sep for q in taken):
                taken.append(p)
                out.append(r._asdict())
    E = pd.DataFrame(out).sort_values(["root", "day"])
    return E.rename(columns={"day": "event_day", "nday": "next_day", "iv": "iv_e", "iv_n": "iv_e_next"})


def main():
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    dst.mkdir(parents=True, exist_ok=True)
    for f in sorted(src.glob("atm_*.parquet")):
        m = f.stem.split("_")[1]
        o = dst / f"atmiv_{m}.parquet"
        if not o.exists():
            atm_month(pd.read_parquet(f)).to_parquet(o, index=False)
            print(m, flush=True)
    A = pd.concat([pd.read_parquet(f) for f in sorted(dst.glob("atmiv_*.parquet"))], ignore_index=True)
    E = detect(A)
    E.to_parquet(dst / "events.parquet", index=False)
    print("events", len(E), "roots", E.root.nunique())


if __name__ == "__main__":
    main()
