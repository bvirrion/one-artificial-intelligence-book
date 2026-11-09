"""Exercise 2: ddof=1 makes the variance unbiased. Does it make the standard deviation unbiased?"""
import math

import numpy as np

rng = np.random.default_rng(22)
x = rng.normal(0.0, 1.0, size=(400_000, 5))
print(f"mean of np.var(ddof=1): {np.var(x, axis=1, ddof=1).mean():.4f}")
print(f"mean of np.std(ddof=1): {np.std(x, axis=1, ddof=1).mean():.4f}")
n = 5
c4 = math.sqrt(2 / (n - 1)) * math.gamma(n / 2) / math.gamma((n - 1) / 2)
print(f"exact: {c4:.4f}")
