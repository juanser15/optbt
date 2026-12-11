"""Cut a small real fixture from the 2025-12-08 OPRA pilot (read-only source): SPY, 2 expiries, 10 strikes near spot."""
import sys
import pyarrow.compute as pc, pyarrow.dataset as ds, pyarrow.parquet as pq

src_def, src_q, out = sys.argv[1], sys.argv[2], sys.argv[3]
d = pq.read_table(src_def)
d = d.filter(pc.equal(d["underlying"], "SPY"))
df = d.to_pandas()
df["k"] = df.strike_price / 1e9
keep = df[df.expiration.dt.strftime("%Y-%m-%d").isin(["2025-12-19", "2026-01-16"]) & df.k.between(670, 690)]
ids = keep.instrument_id.values
pq.write_table(d.filter(pc.is_in(d["instrument_id"], value_set=__import__("pyarrow").array(ids))), f"{out}/databento_spy_20251208_definition.parquet")
q = ds.dataset(src_q).to_table(filter=pc.field("instrument_id").isin(ids))
q = q.replace_schema_metadata({k: v for k, v in (q.schema.metadata or {}).items() if b"databento" not in k})
pq.write_table(q, f"{out}/databento_spy_20251208_cbbo1m.parquet")
print(len(ids), q.num_rows)
