"""A density above 1 is not a probability."""
import numpy as np

rng = np.random.default_rng(10)
x = rng.uniform(0, 0.1, size=1_000_000)
heights, edges = np.histogram(x, bins=5, density=True)
print("bin widths:", (edges[1] - edges[0]).round(4))
print("density=True heights:", heights.round(2))
print("the heights add to:", heights.sum().round(2))
print("the heights times the widths add to:", (heights * np.diff(edges)).sum().round(4))
print("P(x in the first bin):", ((x < edges[1]).mean()).round(4), " which is not", heights[0].round(2))
