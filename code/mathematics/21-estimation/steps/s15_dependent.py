"""A mean of a correlated series: independent resampling against blocks."""
import numpy as np

rng = np.random.default_rng(15)
n, phi, block = 200, 0.8, 20


def series():
    e = rng.normal(size=n + 100)
    x = np.zeros(n + 100)
    for i in range(1, n + 100):
        x[i] = phi * x[i - 1] + e[i]
    return x[100:]


def block_means(x):
    starts = rng.integers(0, n - block + 1, size=(500, n // block))
    return x[starts[:, :, None] + np.arange(block)].reshape(500, n).mean(axis=1)


plain = blocks = 0
for _ in range(500):
    x = series()
    low, high = np.quantile(x[rng.integers(0, n, size=(500, n))].mean(axis=1), [0.025, 0.975])
    plain += low <= 0 <= high
    low, high = np.quantile(block_means(x), [0.025, 0.975])
    blocks += low <= 0 <= high
print(f"independent resampling covers {plain / 500:.3f}")
print(f"blocks of {block} cover {blocks / 500:.3f}")
