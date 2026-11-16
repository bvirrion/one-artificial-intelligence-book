"""Exercise 4: the floor of the flow-matching loss for Gaussian data N(0, c^2), by Monte
Carlo against the formula c^2 / ((1 - t)^2 c^2 + t^2), at three times and over uniform t."""
import math

import _path  # noqa: F401
import torch


def floor(c, t, g, n=400000):
    """Mean of (v - E[v | x_t])^2, with E[v | x_t] = slope * x_t for Gaussian data."""
    x0, noise = c * torch.randn(n, generator=g), torch.randn(n, generator=g)
    xt, v = (1 - t) * x0 + t * noise, noise - x0
    slope = (t - (1 - t) * c * c) / ((1 - t) ** 2 * c * c + t ** 2)
    return float(((v - slope * xt) ** 2).mean())


g = torch.Generator().manual_seed(0)
for c in (0.1, 0.5, 1.0):
    for t in (0.1, 0.5, 0.9):
        exact = c * c / ((1 - t) ** 2 * c * c + t ** 2)
        print(f"c {c:.1f}, t {t:.1f}: Monte Carlo {floor(c, t, g):.4f}, formula {exact:.4f}")
    mc = floor(c, torch.rand(400000, generator=g), g)
    print(f"c {c:.1f}, uniform t: Monte Carlo {mc:.4f}, pi c / 2 = {math.pi * c / 2:.4f}")
