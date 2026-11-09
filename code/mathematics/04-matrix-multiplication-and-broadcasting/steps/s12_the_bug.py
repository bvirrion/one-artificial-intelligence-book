"""A prediction with one extra axis, and a loss that does not notice."""
import numpy as np

rng = np.random.default_rng(5)
n = 200
x = rng.uniform(-1, 1, size=n)
y = 3.0 * x + 0.5 + 0.3 * rng.normal(size=n)

w = np.array([3.0, 0.5])
X = np.column_stack([x, np.ones(n)])
pred = (X @ w)[:, None]
print("pred has shape", pred.shape, " y has shape", y.shape)
print("pred - y has shape", (pred - y).shape)
print("buggy loss:", ((pred - y) ** 2).mean().round(4))
print("true loss: ", ((pred[:, 0] - y) ** 2).mean().round(4))
