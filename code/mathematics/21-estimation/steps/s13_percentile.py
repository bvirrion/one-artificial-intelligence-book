"""Percentile intervals for the mean of 50 uniforms: coverage over 1000 experiments."""
import numpy as np

rng = np.random.default_rng(13)
n, covered = 50, 0
for _ in range(1_000):
    x = rng.random(n)
    means = x[rng.integers(0, n, size=(1_000, n))].mean(axis=1)
    low, high = np.quantile(means, [0.025, 0.975])
    covered += low <= 0.5 <= high
print(f"covers {covered / 1_000:.3f}")
