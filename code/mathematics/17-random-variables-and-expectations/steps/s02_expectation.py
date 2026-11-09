"""Expectation, as a weighted sum and as a long-run mean."""
import numpy as np

values = np.arange(2, 13)
probabilities = np.array([1, 2, 3, 4, 5, 6, 5, 4, 3, 2, 1]) / 36
print("weighted sum:", values @ probabilities)

rng = np.random.default_rng(0)
total = rng.integers(1, 7, size=(1_000_000, 2)).sum(axis=1)
for n in (10, 1_000, 100_000, 1_000_000):
    print(f"mean of the first {n:>8} rows: {total[:n].mean():.4f}")
