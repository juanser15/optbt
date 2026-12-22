"""Monthly consolidated bars -> (1) put-call-parity forwards per (day, root, expiry), (2) near-ATM option closes.

    python tools/build_eq_forwards.py BARS_DIR OUT_DIR

Forward: pairs (K, C, P) with a positive close and volume > 0 on both sides that day; the 6 pairs with the smallest
|C - P|; F = median(K + C - P); mad_rel = median |F_i - F| / F. Discounting is ignored (short-dated; error about
r*T*(C-P), under 5 bp for a month at 5%). Near-ATM bars: strikes within +-35% of F, both types, for expiries with
pairs >= 3 and mad_rel <= 0.5%. Validated before on SPY: median |F - close| about 6 bp."""
import sys
from pathlib import Path

import pandas as pd

KEYS = ["day", "root", "expiry"]


def forwards(b: pd.DataFrame) -> pd.DataFrame:
    t = b[(b.ref > 0) & (b.volume > 0)]
    c = t[t.type == "C"][KEYS + ["strike", "ref"]].rename(columns={"ref": "C"})
    p = t[t.type == "P"][KEYS + ["strike", "ref"]].rename(columns={"ref": "P"})
    m = c.merge(p, on=KEYS + ["strike"])
    m["gap"] = (m.C - m.P).abs()
    m = m.sort_values(KEYS + ["gap"]).groupby(KEYS, sort=False).head(6)
    m["Fi"] = m.strike + m.C - m.P
    out = m.groupby(KEYS).agg(F=("Fi", "median"), pairs=("Fi", "size")).reset_index()
    m = m.merge(out[KEYS + ["F"]], on=KEYS)
    m["dev"] = (m.Fi - m.F).abs() / m.F
    return out.merge(m.groupby(KEYS).dev.median().rename("mad_rel").reset_index(), on=KEYS)


def main():
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    dst.mkdir(parents=True, exist_ok=True)
    for f in sorted(src.glob("bars_*.parquet")):
        m = f.stem.split("_")[1]
        if (dst / f"atm_{m}.parquet").exists():
            continue
        b = pd.read_parquet(f)
        fw = forwards(b)
        fw = fw[fw.F > 0]
        fw.to_parquet(dst / f"fwd_{m}.parquet", index=False)
        ok = fw[(fw.pairs >= 3) & (fw.mad_rel <= 0.005)][KEYS + ["F"]]
        a = b.merge(ok, on=KEYS)
        a = a[(a.strike / a.F - 1).abs() <= 0.35]
        a[KEYS + ["type", "strike", "ref", "volume", "F"]].to_parquet(dst / f".atm_{m}.parquet", index=False)
        (dst / f".atm_{m}.parquet").rename(dst / f"atm_{m}.parquet")
        print(m, len(fw), len(ok), len(a), flush=True)


if __name__ == "__main__":
    main()
