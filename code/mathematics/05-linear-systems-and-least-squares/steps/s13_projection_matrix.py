"""The projection as a matrix, and what its entries add up to."""
import numpy as np

rng = np.random.default_rng(0)
x = rng.uniform(0, 10, size=50)
y = 2.0 + 0.7 * x + rng.normal(size=50)
X = np.column_stack([np.ones(50), x])

P = X @ np.linalg.inv(X.T @ X) @ X.T
print("P has shape", P.shape)
print("P @ P - P, largest:", np.abs(P @ P - P).max())
print("P - P.T, largest:  ", np.abs(P - P.T).max())
print("trace of P:", np.trace(P).round(10), " rank of X:", np.linalg.matrix_rank(X))
print("P @ y against the fit:", np.abs(P @ y - X @ np.linalg.lstsq(X, y, rcond=None)[0]).max())
print("P applied to the first column:", np.abs(P @ X[:, 0] - X[:, 0]).max())
