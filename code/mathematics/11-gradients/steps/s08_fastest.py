"""A thousand random directions against the one that g points to."""
import numpy as np

g = np.array([4.0, 0.584])
rng = np.random.default_rng(0)
best_slope = np.linalg.norm(g)
beaten = 0
slopes = []
for _ in range(1000):
    u = rng.normal(size=2)
    u = u / np.linalg.norm(u)
    slope = g @ u
    slopes.append(slope)
    beaten += slope > best_slope
print("slope along g / |g|:", best_slope.round(6))
print("best of 1000 random directions:", np.max(slopes).round(6))
print("how many beat it:", beaten)
