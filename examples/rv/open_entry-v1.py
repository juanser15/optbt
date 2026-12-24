"""0DTE condors entered at the open and closed at each time, on one-minute real quotes (Dec 2025 to Dec 2026). Mid prices. Args: MINUTE_STORE MARKET"""
import sys
import pandas as pd
from optbt.intraday.data import MinuteStore
from optbt.structures.engine import run_many
from optbt.structures.sources import MinuteSource
from optbt.structures.spec import StructureSpec
L = lambda ty, q, d: dict(type=ty, qty=q, by="delta", value=d); C = [L("P", -1, .15), L("P", 1, .05), L("C", -1, .15), L("C", 1, .05)]; F = [L("P", -1, .5), L("P", 1, .05), L("C", -1, .5), L("C", 1, .05)]
J = [(n, a, b) for n in ("condor", "fly") for a, B in (("09:35", ("10:30", "12:00", "14:00", "15:55", None)), ("10:00", ("12:00", None)), ("12:00", ("14:00", None)), ("14:00", (None,))) for b in B]
sp = [StructureSpec.from_dict(dict(root="SPXW", legs=C if n == "condor" else F, dte=dict(target=0, min=0, max=0), entry=dict(time=a), size=dict(kind="max_loss", value=1), **(dict(exit=dict(mode="time", time=b, dte=0)) if b else {}))) for n, a, b in J]
R = run_many(sp, MinuteSource(MinuteStore(sys.argv[1], sys.argv[2], open_reserved=True), "SPXW"), "2025-12-01", "2026-12-04")
for j, r in zip(J, R): x = 100 * r.trades.points / r.trades.max_loss; print(j, len(x), "media", round(x.mean(), 2), "t", round(x.mean() / x.std() * len(x) ** .5, 1), "gana", round((x > 0).mean() * 100), dict(r.trades.exit_m.value_counts().head(2)), r.trades.entry_m.min(), r.trades.entry_m.max())
