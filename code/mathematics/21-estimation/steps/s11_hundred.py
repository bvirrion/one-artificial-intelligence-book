"""A hundred experiments, a hundred intervals: count the misses."""
import numpy as np
from scipy.stats import t

rng = np.random.default_rng(11)
n, truth = 20, 5.0
x = rng.normal(truth, 2.0, size=(100, n))
half = t.ppf(0.975, n - 1) * x.std(axis=1, ddof=1) / np.sqrt(n)
low, high = x.mean(axis=1) - half, x.mean(axis=1) + half
missed = np.flatnonzero((low > truth) | (high < truth))
print(f"missed: {missed.size} of 100, experiments {missed.tolist()}")
print(f"experiment 0: [{low[0]:.3f}, {high[0]:.3f}]")
