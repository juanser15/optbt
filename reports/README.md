# Reports regenerated from runs (Phase 3 exit)

Each report is one `optbt report` call. Conclusions and trade counts live in `reports/inputs/`.

```bash
python -m optbt.cli report "runs/hmm-surface-v4/accounts.parquet:HMM_front_d20:delta_one_cash=HMM: SPY on, T-bills off" \
  "runs/hmm-surface-v4/accounts.parquet:HMM_4m_d80:options=HMM options, 4m 80-delta" \
  "runs/hmm-surface-v4/accounts.parquet:HMM_1m_d35:options=HMM options, 1m 35-delta" \
  "runs/hmm-surface-v4/accounts.parquet:CALL_4m_d80=Always long calls, 4m 80-delta" \
  --out reports/hmm-surface-v4-report-v1.html --title "HMM regime options study v4: options vs delta-one" \
  --conclusion-file reports/inputs/v4-concl.txt --trades-json reports/inputs/v4-trades.json

python -m optbt.cli report "runs/hmm-gncollar-v7/accounts.parquet:gnc_always_2m_d20_none-v7=Collar overlay always, 2m 20-delta" \
  "runs/hmm-gncollar-v7/accounts.parquet:gnc_riskoff_2m_d20_none-v7=Collar in risk-off only, 2m 20-delta" \
  "runs/hmm-gncollar-v7/accounts.parquet:gnc_always_3m_d25_skew-v7=Collar always, 3m 25-delta, skew filter" \
  "runs/hmm-gncollar-v7/accounts.parquet:BASE_riskoff_2m=HMM: SPY on, T-bills off (2m schedule)" \
  --out reports/hmm-gncollar-v7-report-v1.html --title "Gamma-neutral collar study v7" \
  --conclusion-file reports/inputs/v7-concl.txt --trades-json reports/inputs/v7-trades.json

python tools/export_signals_returns.py --out runs/signals-returns-v1   # checks sums vs signals-study-v2 (max diff 8e-17)
python -m optbt.cli report "runs/signals-returns-v1/returns.parquet:D0_P10_const_prem=D0: constant premium" \
  "runs/signals-returns-v1/returns.parquet:D1_size=D1: size by wing cost" \
  "runs/signals-returns-v1/returns.parquet:D2_skew=D2: structure by put skew" \
  "runs/signals-returns-v1/returns.parquet:D3_term=D3: tenor by term structure" \
  "runs/signals-returns-v1/returns.parquet:S_P10_delta=S: one 10-delta put" \
  --out reports/signals-study-report-v1.html --title "Vol-surface signals study: 10-delta put tail hedge" \
  --conclusion-file reports/inputs/sig-concl.txt --trades-json reports/inputs/sig-trades.json
```

Check: every strategy's CAGR, Sharpe, vol and max DD match the study's own summary.csv / results.csv to the printed
precision. SPY here is the total-return benchmark from external stock bars (max DD −33.7%), not the studies'
LONGSPY account bought through the option store's spot quotes with costs (−34.6%).
