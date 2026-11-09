"""Beta(a, b) and its count update, against the grid."""
import numpy as np
from scipy.stats import beta

p = np.linspace(0, 1, 1001)
a, b = 2.0, 2.0
heads, tails = 7, 3
grid = beta.pdf(p, a, b) * p ** heads * (1 - p) ** tails
grid /= grid.sum() * (p[1] - p[0])
closed = beta.pdf(p, a + heads, b + tails)
print(f"largest gap between the grid and Beta({a + heads:.0f}, {b + tails:.0f}): {np.abs(grid - closed).max():.2e}")
print(f"posterior mean (a + h) / (a + b + n): {(a + heads) / (a + b + heads + tails):.4f}")
print(f"the grid's mean: {(p * grid).sum() * (p[1] - p[0]):.4f}")
