"""The Hessian test: convex where the Hessian is positive semidefinite everywhere."""
import numpy as np


def hessian(f, w, eps=1e-4):
    """Central differences of a scalar function, twice."""
    d = len(w)
    h = np.zeros((d, d))
    for i in range(d):
        for j in range(d):
            e_i, e_j = eps * np.eye(d)[i], eps * np.eye(d)[j]
            h[i, j] = (f(w + e_i + e_j) - f(w + e_i - e_j) - f(w - e_i + e_j) + f(w - e_i - e_j)) / (4 * eps ** 2)
    return h


rng = np.random.default_rng(3)
x, y = rng.normal(size=(50, 3)), rng.normal(size=50)


def least_squares(w):
    return np.mean((x @ w - y) ** 2)


def product(w):
    """A model with two weights that multiply, fitted to the target 1: (w1 w2 - 1)^2."""
    return (w[0] * w[1] - 1) ** 2


for name, f, points in (("least squares", least_squares, rng.normal(size=(3, 3)) * 3),
                        ("(w1 w2 - 1)^2", product, np.array([[1.0, 1.0], [0.0, 0.0], [0.5, -0.5]]))):
    for w in points:
        print(f"{name}: at {np.round(w, 2)}, Hessian eigenvalues {np.round(np.linalg.eigvalsh(hessian(f, w)), 3)}")
