import numpy as np
import pandas as pd

from optbt.intraday.data import read_quotes
from optbt.structures.spec import StructureSpec


def test_packed_quotes_come_back_exactly(tmp_path):
    rng = np.random.default_rng(1)
    q = pd.DataFrame([(c, m) for c in range(5) for m in sorted(rng.choice(390, 60, replace=False))], columns=["cid", "m"])
    b, w = rng.integers(0, 5000, len(q)), rng.integers(1, 40, len(q))
    new = q.cid.ne(q.cid.shift())
    pd.DataFrame(dict(cid=q.cid, dm=np.where(new, q.m, q.m.diff().fillna(0)).astype(int), db=np.where(new, b, pd.Series(b).diff().fillna(0)).astype(int), w=w)).to_parquet(tmp_path / "q.parquet")
    x = read_quotes(tmp_path / "q.parquet", 1, 3)
    k = q.cid.between(1, 3).to_numpy()
    assert (x.m.to_numpy() == q.m[k]).all() and (x.bid.to_numpy() == (b[k] / 100).astype("float32")).all() and (x.ask.to_numpy() == ((b + w)[k] / 100).astype("float32")).all()


def test_hedge_cost_follows_the_underlying():
    L = [dict(type="P", qty=-1, by="points", value=0)]
    c = {r: StructureSpec.from_dict(dict(root=r, legs=L)).hedge_cost for r in ("SPXW", "SPX", "SPY")}
    assert c == dict(SPXW=.15, SPX=.15, SPY=.01)
