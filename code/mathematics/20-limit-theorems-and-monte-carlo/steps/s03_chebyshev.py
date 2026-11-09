"""Chebyshev's bound on a mean, against what actually happens."""
import numpy as np

rng = np.random.default_rng(2)
sigma2 = 0.25
eps = 0.1
for n in (25, 100, 400):
    means = rng.binomial(n, 0.5, size=1_000_000) / n
    actual = (np.abs(means - 0.5) >= eps).mean()
    bound = sigma2 / (n * eps ** 2)
    print(f"N = {n:>3}: P(|mean - 0.5| >= 0.1) = {actual:.6f}   Chebyshev's bound {min(bound, 1):.4f}")
