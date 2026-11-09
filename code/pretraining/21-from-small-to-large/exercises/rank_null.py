"""Exercise 5: the rank correlation of five effects with a random order of five, over all 120 orders."""
import itertools

import numpy as np
from scipy.stats import spearmanr

rhos = np.array([spearmanr(range(5), order).statistic for order in itertools.permutations(range(5))])
for level in (0.5, 0.6, 0.9, 1.0):
    print(f"P(rho >= {level}) = {np.mean(rhos >= level - 1e-9):.3f}")
