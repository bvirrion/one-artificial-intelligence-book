"""Importance sampling: draw from a proposal centred on the event, and weight."""
import math

import numpy as np

truth = 0.5 * math.erfc(4 / math.sqrt(2))
rng = np.random.default_rng(9)
n = 100_000
x = rng.normal(4.0, 1.0, size=n)
weights = np.exp(-0.5 * x ** 2) / np.exp(-0.5 * (x - 4.0) ** 2)
values = (x > 4) * weights
print(f"estimate {values.mean():.4e} +- {values.std(ddof=1) / math.sqrt(n):.1e}   the truth {truth:.4e}")
print(f"hits in the proposal: {(x > 4).sum()}")
