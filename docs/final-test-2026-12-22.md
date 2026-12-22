# Final test, frozen before opening the reserved sessions (2026-09-04 to 2026-12-04)

Rule: state at the previous close. Risk-off (regime file, riskOff): sell the 0DTE condor. Risk-on and MGEX v1 percentile (252 sessions) >= 1/3: sell the 2-day condor
(target 2, 2 to 5 calendar days). Risk-on and percentile < 1/3: no trade.
Condor: 15 delta sold, 5 delta bought, entry 14:00 New York, held to expiry, mid, $0.65 a contract. Risk 1% of the account per day (2-day trades: half each), and 3%.
Primary: hourly price source, same as the study. Secondary: the same trades on 1-minute bid/ask, at mid.
Benchmarks: 0DTE every day, 2-day every day. Reported whatever the outcome. Run once; the rule is not changed afterwards.
