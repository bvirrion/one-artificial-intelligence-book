"""A random variable is a function on outcomes."""
from fractions import Fraction

import numpy as np

outcomes = [(a, b) for a in range(1, 7) for b in range(1, 7)]
exact = {}
for a, b in outcomes:
    exact[a + b] = exact.get(a + b, 0) + Fraction(1, 36)

rng = np.random.default_rng(0)
rolls = rng.integers(1, 7, size=(1_000_000, 2))
total = rolls.sum(axis=1)
counts = np.bincount(total, minlength=13)
print("value  exact     sampled")
for value in range(2, 13):
    print(f"{value:>5}  {str(exact[value]):<8}  {counts[value] / total.size:.4f}")
print("the exact column adds to", sum(exact.values()))
