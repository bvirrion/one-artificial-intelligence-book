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


def mse(pred, y):
    assert pred.shape == y.shape, f"shapes differ: {pred.shape} and {y.shape}"
    return ((pred - y) ** 2).mean()


print("fixed:", mse(pred[:, 0], y).round(4))
print("kept as a column:", mse(pred, y[:, None]).round(4))
print("mean of each column, keepdims:", np.column_stack([x, y]).mean(axis=0, keepdims=True).shape)
print(mse(pred, y))
