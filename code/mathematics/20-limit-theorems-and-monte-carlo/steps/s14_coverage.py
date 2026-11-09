"""Does a 95% interval cover 95% of the time? Plain sampling against a narrow proposal."""
import math

import numpy as np

rng = np.random.default_rng(12)
runs, n = 2_000, 1_000
covered_plain = covered_narrow = 0
for _ in range(runs):
    inside = (rng.random((n, 2)) ** 2).sum(axis=1) <= 1
    m, se = inside.mean(), inside.std(ddof=1) / math.sqrt(n)
    covered_plain += abs(m - math.pi / 4) <= 1.96 * se
    x = rng.normal(0.0, 0.3, size=n)
    v = x ** 2 * np.exp(-0.5 * x ** 2 + 0.5 * (x / 0.3) ** 2) * 0.3
    m, se = v.mean(), v.std(ddof=1) / math.sqrt(n)
    covered_narrow += abs(m - 1) <= 1.96 * se
print(f"quarter circle, N = {n}: covered {covered_plain / runs:.3f}")
print(f"narrow proposal, N = {n}: covered {covered_narrow / runs:.3f}")
