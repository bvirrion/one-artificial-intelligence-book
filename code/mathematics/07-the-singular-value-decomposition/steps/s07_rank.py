"""Rank from the singular values, and what zero means in floating point."""
import numpy as np

rng = np.random.default_rng(1)
A = rng.normal(size=(8, 3))
D = np.column_stack([A, A[:, 0] + A[:, 1]])
S = np.linalg.svd(D, compute_uv=False)
print("singular values:", S)
tol = S.max() * max(D.shape) * np.finfo(float).eps
print("default tolerance:", tol)
print("matrix_rank:", np.linalg.matrix_rank(D))
print("how many are exactly zero:", int((S == 0).sum()))
N = D + 1e-10 * rng.normal(size=D.shape)
print("after noise of 1e-10:", np.linalg.svd(N, compute_uv=False)[-1], "rank", np.linalg.matrix_rank(N))
print("rank with tol=1e-8:", np.linalg.matrix_rank(N, tol=1e-8))
