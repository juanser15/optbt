# Run registry

`registry.jsonl` is the append-only, hash-chained record of every preregistered and post hoc study run
(`optbt.research.registry`). It is tracked in git so a preregistration's commit time precedes its result.
Workflow: commit the package → `tools/prereg_*.py vN` → commit the registry → `tools/run_*.py runs/<study>-vN`
→ commit the registry. `Registry(path).verify()` re-checks the chain.

`archive/registry-unchained-pre-c2-v1.jsonl` holds the entries written before the chain existed (signals study v1,
CBOE validation v1–v3). They are kept for the record and are not chain-verified; their D2/D2b hashes collided.
