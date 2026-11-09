"""P(A | B) and P(B | A) are not the same number."""
import numpy as np

rng = np.random.default_rng(5)
rolls = rng.integers(1, 7, size=(1_000_000, 2))
A = rolls[:, 0] == 6
B = rolls.sum(axis=1) >= 11
print("P(sum >= 11 | first = 6):", round(B[A].mean(), 4), " exact 2/6 =", round(2 / 6, 4))
print("P(first = 6 | sum >= 11):", round(A[B].mean(), 4), " exact 2/3 =", round(2 / 3, 4))
