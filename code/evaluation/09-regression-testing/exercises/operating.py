"""Weekend problem: the gate's operating characteristic. From B's two sampled runs on the pool of
plurals in -s: the detection rate of planted drops by slice size at Holm's first level for seven
slices, the size the formula predicts, and the release's false-alarm rate with seven slices."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from gate import pool  # noqa: E402
from lab.evalstats import holm, mcnemar, mde  # noqa: E402

old, new = np.array(pool(0)), np.array(pool(1))
rng = np.random.default_rng(2)
sd = float((new - old).std())
print(f"pool {len(old)} items; churn: {np.mean(old != new):.3f} of items differ; sd {sd:.3f}")


def p_drop(a, b):
    m = mcnemar(a, b)
    return m.p / 2 if m.b10 > m.b01 else 1.0


def slice_pair(n, drop):
    pick = rng.choice(len(old), n, replace=False)
    a, b = old[pick], new[pick].copy()
    right = np.flatnonzero(b == 1)
    b[rng.choice(right, min(len(right), round(drop * n)), replace=False)] = 0
    return a, b


print("size   caught at -0.05  -0.10  -0.15   80% power predicted at")
for n in (100, 150, 200, 250, 300, 400):
    rates = [np.mean([p_drop(*slice_pair(n, d)) < 0.05 / 7 for _ in range(400)])
             for d in (0.05, 0.10, 0.15)]
    print(f"{n:>4}  {rates[0]:>15.2f}  {rates[1]:.2f}  {rates[2]:.2f}   "
          f"{mde(sd, n, alpha=2 * 0.05 / 7):.3f}")
alarms = [any(holm([p_drop(*slice_pair(200, 0.0)) for _ in range(7)])) for _ in range(1000)]
print(f"seven slices of 200, nothing planted: a release blocked in {np.mean(alarms):.3f}")
