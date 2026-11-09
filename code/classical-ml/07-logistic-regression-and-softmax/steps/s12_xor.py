import numpy as np
from s04_descent import descend

rng = np.random.default_rng(3)
X = rng.uniform(-1, 1, (400, 2))
y = ((X[:, 0] > 0) ^ (X[:, 1] > 0)).astype(int)
w, b = descend(X, y, rate=0.5, steps=2000)
print(f"XOR with two features: accuracy {np.mean((X @ w + b > 0) == y):.3f}")
wide = np.column_stack([X, X[:, 0] * X[:, 1]])
w, b = descend(wide, y, rate=0.5, steps=2000)
print(f"with x1 * x2 added:    accuracy {np.mean((wide @ w + b > 0) == y):.3f}")
