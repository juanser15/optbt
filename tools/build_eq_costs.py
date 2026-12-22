"""Option half-spreads by root and moneyness bucket from OPRA tcbbo days (trades with the BBO at the trade).

    python tools/build_eq_costs.py OUT.parquet FILE1.tcbbo.dbn.zst [FILE2 ...]

Per day, root and expiry with 1-10 calendar days left (event-style options): last BBO of each contract at or after
15:00 ET; mids give the forward F (median of K + Cmid - Pmid over the 6 strikes with smallest |Cmid - Pmid|) and the
ATM straddle move m = straddle / F. Each contract's relative half-spread hs = (ask - bid) / 2 / mid goes into a
bucket by x = |ln(K/F)| / m: body x < 0.5, shoulder 0.5-1.5, wing 1.5-3. Output: median hs per (root, bucket),
plus the straddle's own relative half-spread, with counts."""
import sys

import numpy as np
import pandas as pd
import databento as db

out, files = sys.argv[1], sys.argv[2:]
res = []
for f in files:
    st = db.DBNStore.from_file(f)
    mp = []
    for sym, ivs in st.metadata.mappings.items():
        if len(sym) != 21 or sym[:6].strip()[-1:].isdigit():
            continue
        for iv in ivs:
            mp.append((int(iv["symbol"]), sym))
    mp = pd.DataFrame(mp, columns=["instrument_id", "symbol"]).drop_duplicates("instrument_id")
    last = []
    for df in st.to_df(count=2_000_000, map_symbols=False):
        t = df.index.tz_convert("America/New_York")
        k = t.hour >= 15
        last.append(pd.DataFrame({"instrument_id": df["instrument_id"].to_numpy()[k], "ts": t[k],
                                  "bid": df["bid_px_00"].to_numpy()[k], "ask": df["ask_px_00"].to_numpy()[k]}))
    L = pd.concat(last).sort_values("ts").groupby("instrument_id").tail(1).merge(mp, on="instrument_id")
    day = L.ts.dt.tz_localize(None).dt.normalize()
    s = L.symbol
    L["root"], L["type"] = s.str[:6].str.strip(), s.str[12]
    L["strike"] = s.str[13:].astype(int) / 1000
    L["expiry"] = pd.to_datetime("20" + s.str[6:12], format="%Y%m%d")
    L["dte"] = (L.expiry - day).dt.days
    L = L[(L.dte >= 1) & (L.dte <= 10) & (L.bid > 0) & (L.ask >= L.bid)].copy()
    L["mid"] = (L.bid + L.ask) / 2
    L["hs"] = (L.ask - L.bid) / 2 / L.mid
    c = L[L.type == "C"][["root", "expiry", "strike", "mid", "hs"]]
    p = L[L.type == "P"][["root", "expiry", "strike", "mid", "hs"]]
    m = c.merge(p, on=["root", "expiry", "strike"], suffixes=("C", "P"))
    m["gap"] = (m.midC - m.midP).abs()
    m["Fi"] = m.strike + m.midC - m.midP
    F = m.sort_values("gap").groupby(["root", "expiry"]).head(6).groupby(["root", "expiry"]).Fi.median().rename("F")
    m = m.merge(F.reset_index(), on=["root", "expiry"])
    m["dist"] = (m.strike - m.F).abs()
    atm = m.sort_values("dist").groupby(["root", "expiry"]).head(1).copy()
    atm["mv"] = (atm.midC + atm.midP) / atm.F
    atm["hs_straddle"] = (atm.hsC * atm.midC + atm.hsP * atm.midP) / (atm.midC + atm.midP)
    L = L.merge(atm[["root", "expiry", "F", "mv"]], on=["root", "expiry"])
    L["x"] = np.abs(np.log(L.strike / L.F)) / L.mv
    L["bucket"] = pd.cut(L.x, [0, 0.5, 1.5, 3.0], labels=["body", "shoulder", "wing"], right=False)
    b = L.dropna(subset=["bucket"]).groupby(["root", "bucket"], observed=True).hs.median().unstack()
    b = b.join(atm.groupby("root").hs_straddle.median()).join(atm.groupby("root").size().rename("n_exp"))
    b["file"] = f.split("/")[-1]
    res.append(b.reset_index())
    print(f, len(b), b[["body", "shoulder", "wing", "hs_straddle"]].median().round(4).to_dict(), flush=True)
R = pd.concat(res)
C = R.groupby("root")[["body", "shoulder", "wing", "hs_straddle"]].median()
C["days"] = R.groupby("root").size()
C.reset_index().to_parquet(out, index=False)
print(C.describe().round(4))
