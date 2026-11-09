"""Monte Carlo: the area of a quarter circle, with its error bar."""
import numpy as np

rng = np.random.default_rng(6)
for n in (100, 10_000, 1_000_000):
    points = rng.random((n, 2))
    inside = (points ** 2).sum(axis=1) <= 1
    estimate = inside.mean()
    se = inside.std(ddof=1) / np.sqrt(n)
    off = abs(estimate - np.pi / 4) / se
    print(f"N = {n:>9}: {estimate:.5f} +- {se:.5f}   pi / 4 = {np.pi / 4:.5f}   off by {off:.2f} se")
