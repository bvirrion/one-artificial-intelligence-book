"""Jacobians, always checked against nudging."""
import numpy as np


def num_jac(f, x, h=1e-5):
    """m by n: row i is output i, column j is input j."""
    x = np.asarray(x, dtype=float)
    columns = []
    for j in range(x.size):
        up = x.copy()
        down = x.copy()
        up[j] += h
        down[j] -= h
        columns.append((f(up) - f(down)) / (2 * h))
    return np.column_stack(columns)


rng = np.random.default_rng(2)
X = rng.normal(size=(6, 3))
Y = rng.normal(size=(6, 2))
W = rng.normal(size=(3, 2))


def loss(w):
    e = X @ w.reshape(W.shape) - Y
    return (e * e).sum()


formula = 2 * X.T @ (X @ W - Y)
print("shape of W:", W.shape, " shape of the gradient:", formula.shape)
nudged = num_jac(loss, W.ravel())[0].reshape(W.shape)
print("gap to nudging the flattened W:", np.abs(formula - nudged).max())
