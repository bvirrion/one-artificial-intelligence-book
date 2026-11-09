"""Fifty equations, two unknowns."""
import numpy as np

rng = np.random.default_rng(0)
x = rng.uniform(0, 10, size=50)
y = 2.0 + 0.7 * x + rng.normal(size=50)
X = np.column_stack([np.ones(50), x])
print("X has shape", X.shape)
print(np.linalg.solve(X, y))
