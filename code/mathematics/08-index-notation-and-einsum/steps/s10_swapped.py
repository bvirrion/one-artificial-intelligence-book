"""Two letters swapped, on square matrices: no error. Then the same line with distinct sizes."""
import numpy as np

rng = np.random.default_rng(3)
A = rng.normal(size=(2, 3, 3))
B = rng.normal(size=(2, 3, 3))
right = np.einsum("bij,bjk->bik", A, B)
wrong = np.einsum("bji,bjk->bik", A, B)
print("square: shapes", right.shape, wrong.shape, " largest gap:", np.abs(right - wrong).max().round(3))

A = rng.normal(size=(2, 3, 5))
B = rng.normal(size=(2, 5, 7))
print("distinct sizes, right line:", np.einsum("bij,bjk->bik", A, B).shape)
try:
    np.einsum("bji,bjk->bik", A, B)
except ValueError as error:
    print("distinct sizes, wrong line: ValueError:", error)
