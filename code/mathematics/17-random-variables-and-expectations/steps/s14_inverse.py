"""Turn uniform numbers into any distribution, through the inverse of its CDF."""
import numpy as np

rng = np.random.default_rng(12)
u = rng.random(1_000_000)
rate = 3.0
waits = -np.log(1 - u) / rate
print(f"from uniforms: mean {waits.mean():.4f}, P(> 0.5) {(waits > 0.5).mean():.4f}")
print(f"exact:         mean {1 / rate:.4f}, P(> 0.5) {np.exp(-rate * 0.5):.4f}")

p = np.array([0.6, 0.3, 0.1])
cdf = p.cumsum()
drawn = np.searchsorted(cdf, rng.random(1_000_000))
print("a categorical by the same idea:", (np.bincount(drawn) / drawn.size).round(4))
