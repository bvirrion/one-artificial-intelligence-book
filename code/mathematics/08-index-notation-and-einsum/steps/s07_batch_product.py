"""One matrix product per entry of the batch."""
import numpy as np

rng = np.random.default_rng(2)
A = rng.normal(size=(100, 3, 5))
B = rng.normal(size=(100, 5, 7))

C = np.einsum("bij,bjk->bik", A, B)
print("shape:", C.shape)
print("largest gap to A @ B:", np.abs(C - A @ B).max())
print("largest gap to a loop:", np.abs(C - np.stack([A[n] @ B[n] for n in range(100)])).max())
