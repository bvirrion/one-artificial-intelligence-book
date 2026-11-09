"""Weekend problem: the audit-rate rule. To catch a drop of d in the share right p of a generation's data, with a
one-sided test at level 5 % and power 80 %, grade k = (1.645 + 0.842)^2 p (1 - p) / d^2 items when the level before
the drop is known (an anchor graded once, well), or twice that when it is itself estimated from the previous
generation's audit. The rule, and a check of it by simulation (20000 audits per row).

python audit_rule.py [p] [n]: the share right before the drop (default 0.35) and the items per generation (3000)."""
import sys

import numpy as np

p = float(sys.argv[1]) if len(sys.argv) > 1 else 0.35
n = int(sys.argv[2]) if len(sys.argv) > 2 else 3000
rng = np.random.default_rng(0)
print(f"share right before the drop {p}, {n} items per generation")
print("drop   known level: items  share  power   |  previous generation: items  share  power")
for d in (0.03, 0.05, 0.1, 0.15):
    cells = []
    for factor in (1, 2):
        k = int(np.ceil((1.645 + 0.842) ** 2 * factor * p * (1 - p) / d ** 2))
        after = rng.binomial(k, p - d, 20000) / k
        if factor == 1:
            z = (p - after) / np.sqrt(p * (1 - p) / k)
        else:
            before = rng.binomial(k, p, 20000) / k
            pooled = (before + after) / 2
            z = (before - after) / np.sqrt(np.maximum(2 * pooled * (1 - pooled) / k, 1e-12))
        cells.append(f"{k:5d}  {k / n:5.1%}  {(z > 1.645).mean():5.2f}")
    print(f"{d:4.2f}   {cells[0]:>25s}   |  {cells[1]:>34s}")
