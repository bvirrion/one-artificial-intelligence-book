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


rng = np.random.default_rng(6)
a = rng.normal(size=3)
A = rng.normal(size=(3, 3))
M = rng.normal(size=(5, 3))
b = rng.normal(size=5)

X = rng.normal(size=(5, 3))
Y = rng.normal(size=(5, 2))


def frobenius(w):
    e = X @ w.reshape(3, 2) - Y
    return (e * e).sum()


SHEET = [
    ("a.x", "a", 3, lambda x: a @ x, lambda x: a),
    ("x.x", "2 x", 3, lambda x: x @ x, lambda x: 2 * x),
    ("x.T A x", "(A + A.T) x", 3, lambda x: x @ A @ x, lambda x: (A + A.T) @ x),
    ("|Mx - b|^2", "2 M.T (Mx - b)", 3, lambda x: (M @ x - b) @ (M @ x - b), lambda x: 2 * M.T @ (M @ x - b)),
    ("|x|", "x / |x|", 3, lambda x: np.linalg.norm(x), lambda x: x / np.linalg.norm(x)),
    ("sum(tanh x)", "1 - tanh(x)^2", 3, lambda x: np.tanh(x).sum(), lambda x: 1 - np.tanh(x) ** 2),
    ("|XW - Y|_F^2", "2 X.T (XW - Y)", 6, frobenius, lambda w: (2 * X.T @ (X @ w.reshape(3, 2) - Y)).ravel()),
]
for name, answer, size, fn, grad in SHEET:
    gaps = []
    for _ in range(2):
        x = rng.normal(size=size)
        gaps.append(np.abs(grad(x) - num_jac(fn, x)[0]).max())
    print(f"{name:>12}  ->  {answer:<16} worst gap {max(gaps):.1e}")
