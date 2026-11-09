"""A 95% interval for a mean, mean +- 1.96 standard errors: how often does it hold the truth?"""
import numpy as np
from scipy.stats import t

rng = np.random.default_rng(9)
print("  n   z covers   t factor   t covers")
for n in (50, 10, 5, 3):
    x = rng.normal(5.0, 2.0, size=(100_000, n))
    se = x.std(axis=1, ddof=1) / np.sqrt(n)
    error = np.abs(x.mean(axis=1) - 5.0)
    factor = t.ppf(0.975, n - 1)
    print(f"{n:>3}   {(error <= 1.96 * se).mean():.4f}     {factor:.3f}      {(error <= factor * se).mean():.4f}")
