"""The pseudo-inverse from the pieces of the SVD."""
import numpy as np

rng = np.random.default_rng(0)
x = rng.uniform(0, 10, size=50)
y = 2.0 + 0.7 * x + rng.normal(size=50)
X = np.column_stack([np.ones(50), x, x])

U, S, Vh = np.linalg.svd(X, full_matrices=False)
print("S:", S)
keep = S > S.max() * 1e-12
Xp = (Vh[keep].T / S[keep]) @ U[:, keep].T
print("gap to np.linalg.pinv:", np.abs(Xp - np.linalg.pinv(X)).max())
w = Xp @ y
print("coefficients:", w.round(6))
print("the same as lstsq:", np.allclose(w, np.linalg.lstsq(X, y, rcond=None)[0]))
print("X @ Xp @ X - X, largest:", np.abs(X @ Xp @ X - X).max())
