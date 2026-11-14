"""Exercise 6: twenty proxy steps whose true score is exactly the threshold, 40 items each.
How often is at least one shown above it, without and with Holm's correction?"""
import numpy as np
from lab.evalstats import holm
from scipy import stats

STEPS, N, THRESHOLD, RUNS = 20, 40, 0.80, 2000
rng = np.random.default_rng(6)
naive = corrected = 0
for _ in range(RUNS):
    right = rng.binomial(N, THRESHOLD, STEPS)
    p = [float(stats.binom.sf(r - 1, N, THRESHOLD)) for r in right]
    naive += any(x < 0.05 for x in p)
    corrected += any(holm(p))
print(f"at least one of {STEPS} shown above: {naive / RUNS:.3f} alone, {corrected / RUNS:.3f} after Holm")
