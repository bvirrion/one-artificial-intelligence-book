"""Exercise 8: the block bootstrap's coverage against the block length, for a correlated series."""
import numpy as np

rng = np.random.default_rng(28)
n, phi = 200, 0.8


def series():
    e = rng.normal(size=n + 100)
    x = np.zeros(n + 100)
    for i in range(1, n + 100):
        x[i] = phi * x[i - 1] + e[i]
    return x[100:]


def coverage(block, trials=400, resamples=400):
    hits = 0
    for _ in range(trials):
        x = series()
        starts = rng.integers(0, n - block + 1, size=(resamples, n // block))
        means = x[starts[:, :, None] + np.arange(block)].reshape(resamples, -1).mean(axis=1)
        low, high = np.quantile(means, [0.025, 0.975])
        hits += low <= 0 <= high
    return hits / trials


for block in (1, 5, 10, 20, 40, 100):
    print(f"block {block:>3}: covers {coverage(block):.3f}")
sd = 1 / np.sqrt(1 - phi ** 2)
print(f"standard error of the mean: {1 / (1 - phi) / np.sqrt(n):.4f}   as if independent: {sd / np.sqrt(n):.4f}")
