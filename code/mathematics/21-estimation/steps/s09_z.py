"""A 95% interval for a mean, mean +- 1.96 standard errors: how often does it hold the truth?"""
import numpy as np

rng = np.random.default_rng(9)
for n in (50, 10):
    x = rng.normal(5.0, 2.0, size=(100_000, n))
    se = x.std(axis=1, ddof=1) / np.sqrt(n)
    covered = np.abs(x.mean(axis=1) - 5.0) <= 1.96 * se
    print(f"n = {n:>2}: covers {covered.mean():.4f}")
