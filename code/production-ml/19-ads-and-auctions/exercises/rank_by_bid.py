"""Ranking by bid alone, each winner paying the next bid, against ranking by bid times
pCTR: clicks, revenue and surplus per 1,000 searches."""
import numpy as np
from adkit import upto

S = upto("s08_gsp", "win, price = gsp(value, q_fix)")
for name, q in (("bid x pCTR", S.q_fix), ("bid alone", np.ones_like(S.q_fix))):
    clicks, revenue, surplus = (1000 * x.mean() for x in S.outcome(*S.gsp(S.value, q)))
    print(f"{name:11s}: {clicks:6.1f} clicks, revenue ${revenue:.2f}, "
          f"surplus ${surplus:.2f}")
