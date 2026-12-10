def test_golden_has_required_keys(golden):
    need = [f"v1_1x1_{m}_sum_ret" for m in ("none", "daily", "hourly")]
    need += ["ts_P10_hold_sum_ret", "ts_BX13_hold_sum_ret", "ts_ZCV1_hold_sum_ret", "ts_P10_delta_sum_ret",
             "ts_STR10_gain_sum_ret", "ts_P10_hold_covid_payoff", "sw_3P2C_none_ann_pnl", "sw_3P2C_daily_ann_pnl",
             "sg_D1_size_sum_ret", "sg_D3_term_sum_ret", "sg_S_P10_delta_sum_ret"]
    assert all(k in golden for k in need), [k for k in need if k not in golden]
    assert abs(golden["v1_1x1_none_sum_ret"] - (-0.0444)) < 1e-3
