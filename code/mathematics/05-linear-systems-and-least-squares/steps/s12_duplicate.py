"""The same feature in two columns."""
import numpy as np

rng = np.random.default_rng(0)
x = rng.uniform(0, 10, size=50)
y = 2.0 + 0.7 * x + rng.normal(size=50)
X = np.column_stack([np.ones(50), x, x])
print("rank:", np.linalg.matrix_rank(X), "of", X.shape[1], "columns")

try:
    w = np.linalg.solve(X.T @ X, X.T @ y)
except np.linalg.LinAlgError as err:
    print("normal equations:", err)
else:
    print("normal equations:", w, " residual", np.linalg.norm(y - X @ w).round(4))

w, _, rank, _ = np.linalg.lstsq(X, y, rcond=None)
print("lstsq:", w.round(6), " rank", rank, " residual", np.linalg.norm(y - X @ w).round(4))
other = w + np.array([0.0, 5.0, -5.0])
print("another:", other.round(6), " residual", np.linalg.norm(y - X @ other).round(4))
print("lengths:", np.linalg.norm(w).round(4), np.linalg.norm(other).round(4))

Z = np.column_stack([np.ones(50), x, x / 3])
print("rank with x / 3 as the third column:", np.linalg.matrix_rank(Z))
try:
    w = np.linalg.solve(Z.T @ Z, Z.T @ y)
except np.linalg.LinAlgError as err:
    print("normal equations:", err)
else:
    print("normal equations:", w, " residual", np.linalg.norm(y - Z @ w).round(4))
