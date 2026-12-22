# Engine validation against Cboe BXM and PUT: criteria set before running (2026-12-22)
Replica: tools/cboe_index_replica.py, zero costs, daily-bar store (OPRA trade prices), SPY options, 2013-04 to 2021-09.
Known differences from the index: SPY not SPX, PM close not AM settlement, close price not the roll-window VWAP.
PASS needs all of, for each index:
- monthly return correlation >= 0.97
- |mean annual return gap| <= 1.0 percentage point
- monthly tracking error <= 2.5% annualized
- replica volatility within 10% of the official (relative) on monthly returns
A miss is investigated and fixed or explained by a measured cause; thresholds are not moved.
