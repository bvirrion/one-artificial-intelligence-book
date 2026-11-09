"""Many rare chances: a Poisson distribution, as a limit of binomials."""
import math

import numpy as np

rate = 3.0
print("n, p = 3/n: P(0), P(3), P(6), then the distance to the limit")
limit = [math.exp(-rate) * rate ** k / math.factorial(k) for k in range(40)]
for n in (10, 100, 1_000, 10_000):
    p = rate / n
    pmf = [math.comb(n, k) * p ** k * (1 - p) ** (n - k) if k <= n else 0.0 for k in range(40)]
    gap = max(abs(a - b) for a, b in zip(pmf, limit, strict=True))
    print(f"n = {n:>6}: {pmf[0]:.4f} {pmf[3]:.4f} {pmf[6]:.4f}   largest gap {gap:.1e}")
print(f"the limit:  {limit[0]:.4f} {limit[3]:.4f} {limit[6]:.4f}")
sample = np.random.default_rng(8).poisson(rate, size=1_000_000)
print(f"a sample: mean {sample.mean():.4f}  variance {sample.var():.4f}")
