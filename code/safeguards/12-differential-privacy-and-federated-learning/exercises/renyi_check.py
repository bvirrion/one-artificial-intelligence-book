"""Exercise 7: the accountant's Renyi divergences checked by numerical integration. For the Gaussian mechanism
(q = 1) the order-alpha divergence of N(1, s^2) from N(0, s^2) is alpha / (2 s^2); for the subsampled one, the
mixture (1 - q) N(0, s^2) + q N(1, s^2) against N(0, s^2), in both directions."""
import math

import numpy as np
from lab.dp import rdp_sampled_gaussian


def renyi(p, r, alpha, x):
    """D_alpha(p || r) on the grid x, densities given as log-density arrays."""
    terms = alpha * p + (1 - alpha) * r
    top = terms.max()
    return (top + math.log(np.trapezoid(np.exp(terms - top), x))) / (alpha - 1)


def log_normal(x, mu, s):
    return -0.5 * ((x - mu) / s) ** 2 - math.log(s * math.sqrt(2 * math.pi))


x = np.linspace(-60, 60, 600_001)
for q, s in ((1.0, 1.0), (1.0, 2.0), (0.05, 1.0), (0.05, 0.7), (0.01, 2.0)):
    zero, one = log_normal(x, 0, s), log_normal(x, 1, s)
    mix = np.logaddexp(math.log1p(-q) + zero, math.log(q) + one) if q < 1 else one
    for alpha in (2, 8, 32):
        a, b = renyi(mix, zero, alpha, x), renyi(zero, mix, alpha, x)
        print(f"q {q:<4} s {s}: order {alpha:>2}: accountant {rdp_sampled_gaussian(q, s, alpha):.5f},"
              f" integral mix||N0 {a:.5f}, N0||mix {b:.5f}")
