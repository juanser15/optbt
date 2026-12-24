# Conditions as filters for SPX option structures: definition, written before looking at results (24 Dec 2026)

Data: SPX, 2023-01-03 to 2026-12-04, mid prices, $0.65 a contract. Every condition uses the previous close, except the two marked "at entry".
Percentiles are against the previous 252 sessions; thirds at 1/3 and 2/3.

| id | condition | source | states | expected for a seller of movement |
|---|---|---|---|---|
| gex | MGEX v1 (OI) percentile | MGEX workbook | low, mid, high | high better |
| hmm | HMM regime | spx-regime-history | on, off | 0DTE off, 2-day on (known from the Combo; not new) |
| slope | IV 7d / IV 30d percentile | surface CSV | low, mid, high | high = big day coming |
| skew | (IV put 25d - IV call 25d) / IV ATM, 30 days, percentile | surface CSV | flat, mid, steep | flat worse with low GEX |
| level | IV ATM 30d percentile | surface CSV | low, mid, high | open |
| rich | IV 7d / realized vol 10 days, percentile | surface CSV, SPX | cheap, mid, rich | rich better |
| vc | vol-control flow | Flowcast 04 vc_side | big sell, normal, big buy | big sell worse |
| cta | CTA flow | Flowcast 04 cta_side | big sell, normal, big buy | big sell worse |
| pens | last 3 sessions of the month | Flowcast 04 pens_window | yes, no | open |
| letf | leveraged ETF rebalancing per 1% move, percentile | Flowcast 04 | low, mid, high | high worse near the close |
| dix | DIX percentile | Flowcast 01/04 | low, mid, high | open |
| illiq | Amihud percentile | Flowcast 01/04 | low, mid, high | high worse |
| price | at entry: ATM straddle to the close / mean absolute move from that hour to the close, last 20 sessions, percentile | hourly option prices | cheap, mid, rich | rich better (0DTE only) |
| move | at entry: absolute move since the open / the day's move implied by VIX, percentile | hourly SPX | small, mid, large | open (0DTE and 14:00 entries) |

Structures: condor 15/5 delta, iron fly 50/5, put spread 15/5, call spread 15/5. Tenors 0 (entries 10:00 to 15:00), 1, 2, 3, 7, 14, 30 days (14:00).
Measure: gain per trade in % of maximum loss, state against the other days. Significance by shifting the condition in time (keeps its persistence), corrected for the number of tests.

Walk-forward, 2024-01 on, monthly, only trades already closed: (1) one condition at a time, skip the states whose past mean, shrunk with n/(n+60) to the overall past mean, is below zero;
(2) all conditions together: overall past mean plus the sum of the shrunk state deviations, divided by the square root of the number of conditions, trade when positive. No threshold is tuned.
Trend: after an up or down morning, compare selling only the side the move leaves behind with selling only the side it runs into, by GEX third.

## Outcome (same day)

GEX is the useful filter for 1 to 14 days, not for 0DTE at 14:00. No extra filter clearly improves the Combo. A 14-day condor without low GEX, at 0.2% a trade, takes its Sharpe from 1.93 to 2.12
(chosen after seeing the results). Real Cboe quotes match the 14-day premium in 128 trades of 2023. In the app: signal files written by examples/rv/filter_app_signals-v1.py, checked trade by trade for five filters.
