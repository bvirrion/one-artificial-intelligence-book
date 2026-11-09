"""Fit a line through fifty points."""
import numpy as np

rng = np.random.default_rng(0)
x = rng.uniform(0, 10, size=50)
y = 2.0 + 0.7 * x + rng.normal(size=50)
X = np.column_stack([np.ones(50), x])

by_normal = np.linalg.solve(X.T @ X, X.T @ y)
by_lstsq, _, rank, _ = np.linalg.lstsq(X, y, rcond=None)
r = y - X @ by_normal
print("normal equations:", by_normal.round(6))
print("np.linalg.lstsq: ", by_lstsq.round(6), " rank", rank)
print("X.T @ r:", X.T @ r)
print("mean of the residual:", r.mean())
print("length of the residual:", np.linalg.norm(r).round(4))

z = x[:, None]
slope = np.linalg.solve(z.T @ z, z.T @ y)
r0 = y - z @ slope
print("no intercept column, slope:", slope.round(6))
print("z.T @ r0:", z.T @ r0)
print("mean of the residual:", r0.mean().round(4))
print("length of the residual:", np.linalg.norm(r0).round(4))
