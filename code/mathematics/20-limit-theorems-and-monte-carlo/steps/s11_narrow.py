"""E[x^2] under N(0, 1), which is 1, by importance sampling from three proposals."""
import math

import numpy as np

rng = np.random.default_rng(10)
n = 100_000


def estimate(scale):
    x = rng.normal(0.0, scale, size=n)
    log_w = -0.5 * x ** 2 + 0.5 * (x / scale) ** 2 + math.log(scale)
    values = x ** 2 * np.exp(log_w)
    return values.mean(), values.std(ddof=1) / math.sqrt(n), np.exp(log_w)


for scale in (0.3, 0.1, 2.0):
    value, se, _ = estimate(scale)
    print(f"proposal N(0, {scale}^2): {value:.4f} +- {se:.4f}")
