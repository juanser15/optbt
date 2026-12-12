"""0DTE SPY iron condor: every day at 10:30, short 10Δ put and call, long 5Δ wings, same-day expiry.
Settled on the official close; optional exits via ExitAt. 1m clock."""
from optbt.spec.rules import ExitAt
from optbt.spec.strategy import Contracts, Daily, Leg, NearestExpiry, Strategy

legs = (Leg("P", delta=-0.10, qty=-1), Leg("C", delta=0.10, qty=-1),
        Leg("P", delta=-0.05, qty=1), Leg("C", delta=0.05, qty=1))
strategy = Strategy("SPY", Daily("10:30"), legs, NearestExpiry(min_dte=0), Contracts(1), settle="close")
strategy_exits = Strategy("SPY", Daily("10:30"), legs, NearestExpiry(min_dte=0), Contracts(1), settle="close",
                          rules=(ExitAt(take_profit=0.5, stop_loss=2.0),))
