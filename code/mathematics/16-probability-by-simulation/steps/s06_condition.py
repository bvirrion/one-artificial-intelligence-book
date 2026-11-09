"""Conditioning is keeping rows."""
import numpy as np

rng = np.random.default_rng(4)
rolls = rng.integers(1, 7, size=(1_000_000, 2))
total = rolls.sum(axis=1)
A = total == 7
B = rolls[:, 0] >= 5

kept = A[B]
print("rows kept:", kept.size, "of", A.size)
print("P(A | B), keeping rows:", round(kept.mean(), 5))
print("P(A and B) / P(B):     ", round((A & B).mean() / B.mean(), 5))
print("P(A), before we knew:  ", round(A.mean(), 5))

A = total == 11
print("for sum = 11: P(A) =", round(A.mean(), 4), " P(A | B) =", round(A[B].mean(), 4))
