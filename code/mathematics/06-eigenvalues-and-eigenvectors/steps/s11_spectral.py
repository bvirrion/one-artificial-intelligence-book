"""A symmetric matrix: orthonormal eigenvectors, and the matrix rebuilt from them."""
import numpy as np

rng = np.random.default_rng(1)
M = rng.normal(size=(4, 4))
A = (M + M.T) / 2
values, V = np.linalg.eigh(A)
L = np.diag(values)
print("eigenvalues:", values.round(4))
print("largest gap in V.T V - I:", np.abs(V.T @ V - np.eye(4)).max())
print("largest gap in V L V.T - A:", np.abs(V @ L @ V.T - A).max())
rebuilt = sum(values[i] * np.outer(V[:, i], V[:, i]) for i in range(4))
print("largest gap in the sum of pieces:", np.abs(rebuilt - A).max())
