"""Per-event surface reads at the pre-event close and next-day outcomes, from daily closes (research layer).

    python tools/build_eq_event_reads.py PREP_DIR EV_DIR

For each detected event (root, event_day d, next_day d1):
- expiries after d with a parity forward; e1 = first expiry with >= 1 trading day left (contains the event);
- level: straddle(e1)/F; event variance e from w(T) = e + s^2 T fitted on the first 4 expiries (T = trading days/252);
- smile on e1 in vol space (Black-76 on closes, traded strikes only): ATM, 25d/10d put and call IVs;
  rr25 = c25 - p25, bf25 = (c25 + p25)/2 - atm, same for 10d; *_n = divided by ATM IV;
- term: front ATM IV / ATM IV of the expiry nearest 21 trading days;
- outcome: forward move d -> d1 on e1 (or the nearest common expiry), and every e1 contract's close at d1 so
  structures can be marked (strikes kept within +-35% of F).
Writes EV_DIR/reads.parquet and EV_DIR/legs.parquet (contracts of e1 on d and d1)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_eq_events import tdays  # noqa: E402


def black(F, K, T, s, typ):
    d1 = (np.log(F / K) + 0.5 * s * s * T) / (s * np.sqrt(T))
    d2 = d1 - s * np.sqrt(T)
    return F * norm.cdf(d1) - K * norm.cdf(d2) if typ == "C" else K * norm.cdf(-d2) - F * norm.cdf(-d1)


def iv(px, F, K, T, typ):
    intr = max(F - K, 0.0) if typ == "C" else max(K - F, 0.0)
    if not (px > intr + 1e-6) or T <= 0:
        return np.nan
    try:
        return brentq(lambda s: black(F, K, T, s, typ) - px, 1e-3, 20.0)
    except ValueError:
        return np.nan


def smile(g, F, T):
    rows = []
    for r in g.itertuples(index=False):
        if (r.type == "P" and r.strike > F) or (r.type == "C" and r.strike < F):
            continue
        v = iv(r.ref, F, r.strike, T, r.type)
        if np.isfinite(v):
            d1 = (np.log(F / r.strike) + 0.5 * v * v * T) / (v * np.sqrt(T))
            rows.append((r.type, r.strike, v, norm.cdf(d1) if r.type == "C" else norm.cdf(d1) - 1))
    return pd.DataFrame(rows, columns=["type", "K", "iv", "delta"])


def at_delta(S, typ, dl):
    s = S[S.type == typ].sort_values("delta")
    if len(s) < 2 or not (s.delta.min() <= dl <= s.delta.max()):
        return np.nan
    return float(np.interp(dl, s.delta, s.iv))


def reads_for(day_rows, d):
    ex = sorted(day_rows.expiry.unique())
    out = []
    for e in ex:
        g = day_rows[(day_rows.expiry == e) & (day_rows.volume > 0) & (day_rows.ref > 0)]
        td = int(tdays(pd.Series([d]), pd.Series([e]))[0])
        if td < 1 or g.empty:
            continue
        T = td / 252
        F = float(g.F.iloc[0])
        c = g[g.type == "C"].set_index("strike").ref
        p = g[g.type == "P"].set_index("strike").ref
        ks = c.index.intersection(p.index)
        if len(ks) == 0:
            continue
        K = float(ks[np.argmin(np.abs(ks - F))])
        if abs(K / F - 1) > 0.05:
            continue
        a = np.nanmean([iv(c[K], F, K, T, "C"), iv(p[K], F, K, T, "P")])
        out.append(dict(expiry=e, td=td, T=T, F=F, K=K, straddle=float(c[K] + p[K]), atm=a, w=a * a * T, g=g))
    return out


def main():
    prep, evd = Path(sys.argv[1]), Path(sys.argv[2])
    E = pd.read_parquet(evd / "events.parquet")
    cache = {}

    def day(dt):
        m = pd.Timestamp(dt).strftime("%Y-%m")
        if m not in cache:
            f = prep / f"atm_{m}.parquet"
            cache[m] = pd.read_parquet(f) if f.exists() else None
            if len(cache) > 3:
                cache.pop(next(iter(cache)))
        a = cache[m]
        return None if a is None else a[a.day == pd.Timestamp(dt)]

    R, L = [], []
    for ev in E.sort_values("event_day").itertuples():
        a0, a1 = day(ev.event_day), day(ev.next_day)
        if a0 is None or a1 is None:
            continue
        a0, a1 = a0[a0.root == ev.root], a1[a1.root == ev.root]
        X = reads_for(a0, ev.event_day)
        if len(X) < 2:
            continue
        x1 = X[0]
        S = smile(x1["g"], x1["F"], x1["T"])
        A = np.c_[np.ones(min(4, len(X))), [x["T"] for x in X[:4]]]
        coef, *_ = np.linalg.lstsq(A, np.array([x["w"] for x in X[:4]]), rcond=None) if len(X) >= 3 else ([np.nan, np.nan],)
        tdist = [abs(x["td"] - 21) for x in X]
        x30 = X[int(np.argmin(tdist))]
        r = dict(root=ev.root, event_day=ev.event_day, next_day=ev.next_day, expiry=x1["expiry"], td=x1["td"],
                 F=x1["F"], K_atm=x1["K"], straddle=x1["straddle"], im=x1["straddle"] / x1["F"], atm=x1["atm"],
                 atm30=x30["atm"], event_var=coef[0], base_var=coef[1], n_exp=len(X),
                 p25=at_delta(S, "P", -0.25), c25=at_delta(S, "C", 0.25), p10=at_delta(S, "P", -0.10),
                 c10=at_delta(S, "C", 0.10))
        r["rr25"], r["bf25"] = r["c25"] - r["p25"], (r["c25"] + r["p25"]) / 2 - r["atm"]
        r["rr10"], r["bf10"] = r["c10"] - r["p10"], (r["c10"] + r["p10"]) / 2 - r["atm"]
        for k in ("rr25", "bf25", "rr10", "bf10"):
            r[k + "_n"] = r[k] / r["atm"]
        r["term"] = r["atm"] / r["atm30"]
        g1 = a1[a1.expiry == x1["expiry"]]
        F1 = float(g1.F.iloc[0]) if len(g1) else np.nan
        if not np.isfinite(F1):
            later = a1[a1.expiry > ev.next_day].sort_values("expiry")
            F1 = float(later.F.iloc[0]) if len(later) else np.nan
        r["F_next"], r["move"] = F1, F1 / x1["F"] - 1
        R.append(r)
        legs = pd.concat([x1["g"].assign(when="d0"), a1[a1.expiry == x1["expiry"]].assign(when="d1")])
        L.append(legs.assign(root=ev.root, event_day=ev.event_day)[["root", "event_day", "when", "expiry", "type",
                                                                     "strike", "ref", "volume", "F"]])
    pd.DataFrame(R).to_parquet(evd / "reads.parquet", index=False)
    pd.concat(L).to_parquet(evd / "legs.parquet", index=False)
    print("reads", len(R))


if __name__ == "__main__":
    main()
