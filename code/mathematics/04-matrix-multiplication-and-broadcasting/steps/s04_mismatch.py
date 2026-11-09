"""The product written as three loops, for any compatible shapes."""
import numpy as np


def product(A, B):
    m, n = A.shape
    n2, p = B.shape
    assert n == n2
    out = np.zeros((m, p))
    for i in range(m):
        for j in range(p):
            for k in range(n):
                out[i, j] += A[i, k] * B[k, j]
    return out


rng = np.random.default_rng(0)
A = rng.integers(-3, 4, size=(2, 3)).astype(float)
B = rng.integers(-3, 4, size=(3, 4)).astype(float)
print("A has shape", A.shape, " B has shape", B.shape)
print(product(A, B))
print("the same as @:", np.array_equal(product(A, B), A @ B))
print("A @ B has shape", (A @ B).shape)
print("B @ A:")
print(B @ A)
