"""One model per region, each with its own cost-optimal threshold."""
import numpy as np
from fairkit import X, best, fit, region, table, train, val

p = fit()
table(f"one model, one threshold {best(p)}", p >= best(p))
q = np.zeros(len(p))
for r in ("A", "B"):
    m = region == r
    q[m] = fit(X, train & m)[m]
g = {r: best(q, val & (region == r)) for r in ("A", "B")}
block = np.zeros(len(p), bool)
for r in ("A", "B"):
    block |= (region == r) & (q >= g[r])
table(f"one model a region, thresholds A {g['A']}, B {g['B']}", block)
