"""Long the body, short the tails: +1 call 40Δ and +1 put 40Δ, short the 15Δ call and put in one shared ratio.
Ratio: gamma_neutral (gamma neutral at entry, at mid / vendor gamma). Monthly roll on the first trading day into the nearest
standard monthly with >= 28 DTE; no delta hedge (the overlay keeps its directional exposure); default costs."""
from optbt.spec.strategy import Contracts, Hedge, Leg, Monthly, NearestMonthly, Strategy

legs = (Leg("C", delta=0.40, qty=1), Leg("P", delta=-0.40, qty=1),
        Leg("C", delta=0.15, qty="gamma_neutral"), Leg("P", delta=-0.15, qty="gamma_neutral"))
strategy = Strategy("SPY", Monthly(), legs, NearestMonthly(min_dte=28), Contracts(1), hedge=Hedge("none"))
