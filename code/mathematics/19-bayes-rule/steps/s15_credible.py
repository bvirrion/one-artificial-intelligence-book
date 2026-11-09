"""Credible intervals from Beta quantiles, and how often they cover when the bias comes from the prior."""
import numpy as np
from scipy.stats import beta

for heads, n in ((7, 10), (70, 100), (700, 1_000)):
    low, high = beta.ppf([0.025, 0.975], 1 + heads, 1 + n - heads)
    print(f"{heads:>4} of {n:>5}: 95% interval [{low:.3f}, {high:.3f}]  width {high - low:.3f}")

rng = np.random.default_rng(7)
coins = rng.random(200_000)
heads = rng.binomial(10, coins)
low, high = beta.ppf(0.025, 1 + heads, 11 - heads), beta.ppf(0.975, 1 + heads, 11 - heads)
covered = (low <= coins) & (coins <= high)
print(f"bias drawn from the prior, 10 flips: the interval holds it {covered.mean():.4f} of the time")
