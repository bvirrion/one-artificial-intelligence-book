"""The standard normal density: its shape, its area, and how much of it lies near the mean."""
import numpy as np


def density(x, mu=0.0, sigma=1.0):
    return np.exp(-0.5 * ((x - mu) / sigma) ** 2) / (sigma * np.sqrt(2 * np.pi))


rng = np.random.default_rng(0)
x = rng.normal(size=1_000_000)
heights, edges = np.histogram(x, bins=np.arange(-3, 3.5, 1.0), density=True)
centres = (edges[:-1] + edges[1:]) / 2
grid = np.linspace(-8, 8, 16_001)
print("area under the density:", (density(grid) * (grid[1] - grid[0])).sum().round(8))
for k in (1, 2, 3):
    inside = (np.abs(x) < k).mean()
    print(f"within {k} sigma: {inside:.4f}")
print("density at 0:", density(0.0).round(4))
print("bar over [0, 1]:", heights[3].round(4), " density at 0.5:", density(0.5).round(4))
