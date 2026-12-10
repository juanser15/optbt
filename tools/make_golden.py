"""Freeze golden numbers from the validated 2026-12-10 study outputs into tests/golden/golden_v1.json."""
import json, pickle, sys
from pathlib import Path

SRC = Path(sys.argv[1] if len(sys.argv) > 1 else "/home/claude/spyth")
OUT = Path(__file__).resolve().parents[1] / "tests" / "golden" / "golden_v1.json"


def sig(x: float) -> float:
    return float(f"{float(x):.12g}")


def main() -> None:
    g = {}
    sim = pickle.load(open(SRC / "sim_results.pkl", "rb"))
    for m in ("none", "daily", "hourly"):
        o, nreb = sim[("1x1", m)]
        g[f"v1_1x1_{m}_sum_ret"] = sig(o.ret.sum())
        g[f"v1_1x1_{m}_rebalances"] = int(nreb)
    ts = pickle.load(open(SRC / "ts_results.pkl", "rb"))["RES"]
    for s in ("P10", "P05", "STR10", "BX13", "ZCV1"):
        for t in ("hold", "delta", "gain"):
            if (s, t) in ts:
                o, ev = ts[(s, t)]
                g[f"ts_{s}_{t}_sum_ret"] = sig(o.ret.sum())
                g[f"ts_{s}_{t}_resets"] = int(o.reset.sum())
    T = pickle.load(open(SRC / "ts_metrics.pkl", "rb"))["T"]
    row = T[(T.struct == "P10") & (T.trigger == "hold")].iloc[0]
    g["ts_P10_hold_covid_payoff"] = sig(row.pay_Covid)
    g["ts_P10_hold_k"] = sig(row.k)
    sw = pickle.load(open(SRC / "sw_results.pkl", "rb"))["T"]
    for m in ("none", "daily"):
        r = sw[(sw.puts == 3) & (sw.calls == 2) & (sw["mode"] == m)].iloc[0]
        g[f"sw_3P2C_{m}_ann_pnl"] = sig(r.ann_pnl)
    sg = pickle.load(open(SRC / "sg_results.pkl", "rb"))["RES"]
    for k in ("D1_size", "D3_term", "S_P10_delta"):
        g[f"sg_{k}_sum_ret"] = sig(sg[k][0].ret.sum())
        g[f"sg_{k}_resets"] = int(sg[k][0].reset.sum())
    OUT.write_text(json.dumps(g, indent=1, sort_keys=True))
    print(f"wrote {len(g)} keys to {OUT}")


if __name__ == "__main__":
    main()
