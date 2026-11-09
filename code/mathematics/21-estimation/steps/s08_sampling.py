"""Repeat the experiment: the spread of the fitted slope, and its formula."""
import numpy as np

rng = np.random.default_rng(8)
x = np.linspace(0, 10, 30)
A = np.column_stack([np.ones_like(x), x])
slopes = []
for _ in range(20_000):
    y = 2.0 + 0.5 * x + rng.normal(0.0, 0.3, size=x.size)
    slopes.append(np.linalg.lstsq(A, y, rcond=None)[0][1])
slopes = np.array(slopes)
print(f"mean of the slopes: {slopes.mean():.5f}")
print(f"spread of the slopes: {slopes.std():.5f}")
print(f"sigma / sqrt(sum (x - mean)^2): {0.3 / np.sqrt(((x - x.mean()) ** 2).sum()):.5f}")
