# HMM risk-off structures (study v5) — short design

**Intent (John):** beat SPY buy & hold. Keep SPY in risk-on; in risk-off catch sharp moves (convexity) without the
theta drag of plain long options. Brainstormed 2026-12-10: naked puts bleed 2–3%/yr outside 2020; collar = stay
invested with a floor; gamma-neutral structures pay roughly only the skew.

**Goal / pass:** each variant beats SPY buy & hold on CAGR *and* Sharpe after costs, and beats the SPY-on/T-bills-off
baseline (annual return, paired block bootstrap p < 0.10); BH reported across the family. Anti-goal: a result
carried by one event presented as an edge (report ex-Feb–Apr 2020).

**Constraints:** options store 2012-03 → 2023-08, monthlies/quarter-ends only (front = nearest monthly ≥ 8 DTE);
regimes = spx-regime-history_1 (riskOff), t1; accounts resized to equity at every roll, free cash in T-bills.

**Approaches considered:** (1) naked puts in risk-off — rejected, bleed; (2) collar on 1× SPY — kept; (3) gamma-neutral
put backspread on T-bills — kept; (4) small first-expiry put on T-bills — kept; (5) gamma-neutral collar — kept (John's
idea). All four kept variants run in one preregistered grid (picked by John: "beat SPY", "gamma neutral collar").

**Variants (risk-off leg; risk-on = 1× SPY throughout), tenors front/1m, wing δ ∈ {25, 35}:**
- collar: 1× SPY + long put −δ + short call +δ, one contract per 100 shares of equity.
- gn_collar: 1× SPY + short call +δ (1) + long put −δ, put qty set so book gamma = 0 at entry (vendor gamma).
- backspread: T-bills + short 50Δ put (1) + long −δ puts, qty for gamma = 0 at entry; one short per 100 shares.
- small_put: T-bills + long put −δ sized to −0.3× equity delta, first expiry of each risk-off regime only.

**Builder's calls:** new Leg.qty = "gamma_neutral" (one per book; loop engine only); replay choice "opt+stock" (option
units and long shares together); trades counted per structure open/close plus stock trades.
