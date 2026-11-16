"""Exercise 5: the noise of a velocity estimated from the last k centres, each with noise of
standard deviation s per coordinate, by the difference of two (k = 2) or a least-squares line."""
import numpy as np

s = 0.5 / np.sqrt(2)                                      # a centre: mean of two noisy corners
rng = np.random.default_rng(0)
for k in (2, 3, 5, 10):
    t = np.arange(k) - (k - 1) / 2
    x = rng.normal(0, s, (100_000, k))                    # a still object: true velocity 0
    slope = x @ t / (t @ t)
    print(f"k = {k:2d}: measured {slope.std():.3f}, formula s * sqrt(12 / (k (k^2 - 1)))"
          f" = {s * np.sqrt(12 / (k * (k * k - 1))):.3f}")
