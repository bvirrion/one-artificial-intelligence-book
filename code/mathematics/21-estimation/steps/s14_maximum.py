"""Percentile intervals for the maximum of 50 uniforms: coverage over 1000 experiments."""
import numpy as np

rng = np.random.default_rng(14)
n, covered, ties = 50, 0, []
for _ in range(1_000):
    x = rng.random(n)
    maxima = x[rng.integers(0, n, size=(1_000, n))].max(axis=1)
    low, high = np.quantile(maxima, [0.025, 0.975])
    covered += low <= 1.0 <= high
    ties.append((maxima == x.max()).mean())
print(f"covers {covered / 1_000:.3f}")
print(f"resamples whose maximum is the sample's: {np.mean(ties):.4f}")
print(f"1 - (1 - 1/n)^n = {1 - (1 - 1 / n) ** n:.4f}")
