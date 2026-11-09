"""The volume of the unit ball: a grid against sampling, with the same number of points."""
import math

import numpy as np


def exact(d):
    return math.pi ** (d / 2) / math.gamma(d / 2 + 1)


def grid(d, per_axis):
    centres = (np.arange(per_axis) + 0.5) / per_axis * 2 - 1
    total = np.zeros(1)
    for _ in range(d):
        total = (total[:, None] + centres[None, :] ** 2).ravel()
    return (total <= 1).mean() * 2 ** d


rng = np.random.default_rng(7)
print(" d   points    exact    grid    sampled   grid error  sample error")
for d, per_axis in ((2, 1_000), (3, 100), (5, 16), (10, 4)):
    n = per_axis ** d
    sampled = ((rng.random((n, d)) * 2 - 1) ** 2).sum(axis=1) <= 1
    s = sampled.mean() * 2 ** d
    g = grid(d, per_axis)
    print(f"{d:>2} {n:>8}  {exact(d):.5f}  {g:.5f}  {s:.5f}   {abs(g - exact(d)):.1e}     {abs(s - exact(d)):.1e}")
