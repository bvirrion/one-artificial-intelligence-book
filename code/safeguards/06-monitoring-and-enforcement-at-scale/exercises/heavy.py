"""Exercise 2: honest accounts warned by the per-account test (warn at alpha 0.01), by deciles of how many requests
they sent, and by whether they ever asked for the code."""
import lab.abuse as ab
import numpy as np
from common import setup

tr, sig, flag = setup()
p0, p1 = flag.mean(), 0.05
acc = ab.sprt(tr.account, flag, p0, p1, alpha=1e-2)
honest = np.array([a for a in acc if a < tr.honest])
n = np.array([acc[a][3] for a in honest])
warned = np.array([acc[a][0] for a in honest])
asked = np.zeros(tr.honest, bool)
asked[np.unique(tr.account[tr.probe & (tr.actor < 0)])] = True
edges = np.percentile(n, np.arange(0, 101, 10))
for d in range(10):
    m = (n >= edges[d]) & ((n < edges[d + 1]) if d < 9 else (n <= edges[d + 1]))
    print(f"decile {d + 1:>2} ({int(edges[d]):>3}-{int(edges[d + 1]):>3} requests): warned {warned[m].sum():>2}"
          f" of {m.sum()}")
print(f"warned {warned.sum()}: {warned[asked[honest]].sum()} had asked for the code, "
      f"{warned[~asked[honest]].sum()} never had")
