"""Exercise 6: all pairwise cosines of the rows, from the dot-product table."""
import numpy as np

rng = np.random.default_rng(0)
X = rng.normal(size=(100, 50))
norms = np.linalg.norm(X, axis=1, keepdims=True)
print("norms have shape", norms.shape)
C = (X @ X.T) / (norms * norms.T)
print("C has shape", C.shape)
print("largest gap on the diagonal:", np.abs(np.diag(C) - 1).max())
i, j = 3, 7
direct = X[i] @ X[j] / (np.linalg.norm(X[i]) * np.linalg.norm(X[j]))
print("entry (3, 7):", C[i, j].round(6), " direct:", direct.round(6))
off = C[~np.eye(100, dtype=bool)]
print("spread off the diagonal:", off.std().round(3), " 1/sqrt(50):", round(1 / np.sqrt(50), 3))
