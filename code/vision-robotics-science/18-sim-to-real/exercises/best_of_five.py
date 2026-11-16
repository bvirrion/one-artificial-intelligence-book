"""Exercise 7: how much reporting the best of k policies inflates a success rate measured on
100 starts, when every policy truly succeeds with probability p."""
import numpy as np

rng = np.random.default_rng(0)
for p in (0.5, 0.9):
    for k in (1, 5, 20):
        best = rng.binomial(100, p, (100_000, k)).max(1) / 100
        print(f"p {p}, best of {k:2d}: reported {best.mean():.3f} on average")
