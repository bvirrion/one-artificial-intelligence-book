"""A matrix product as a sum of outer products: column k of A times row k of W, for every k.
Each term is a full grid of multiplies, the shape a matrix unit is built to do at once."""
import numpy as np

rng = np.random.default_rng(0)
M, K, N = 4, 4, 4
A, W = rng.standard_normal((M, K)), rng.standard_normal((K, N))

C = np.zeros((M, N))
for k in range(K):
    C += np.outer(A[:, k], W[k, :])        # M x N multiplies, all independent
print(f"{K} outer products of {M} x {N}: {K * M * N} multiply-adds")
print(f"largest difference from A @ W: {np.abs(C - A @ W).max():.1e}")
