"""The sampler on the same 50 steps at three periods: more samples, a narrower interval. The
half-width of the product's 95 % interval against 1 / sqrt(samples)."""
import math
import sys

import common  # noqa: F401
from s01_program import step
from sampler import Sampler

sys.setswitchinterval(1e-4)
for period in (0.008, 0.002, 0.0005):
    with Sampler(period=period) as sampler:
        for _ in range(50):
            step()
    counts = sampler.flat()
    n = sum(counts.values())
    p = counts["product"] / n
    half = 1.96 * math.sqrt(p * (1 - p) / n)
    print(f"period {period * 1e3:3.1f} ms: {n:5d} samples, product {p:6.1%} +- {half:5.1%}, "
          f"half-width x sqrt(n) = {half * math.sqrt(n):.2f}")
