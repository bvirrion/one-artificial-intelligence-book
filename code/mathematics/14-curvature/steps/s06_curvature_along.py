"""The Hessian, from differences of gradients."""
import numpy as np


def num_grad(f, x, h=1e-5):
    x = np.asarray(x, dtype=float)
    g = np.zeros_like(x)
    for i in range(x.size):
        up, down = x.copy(), x.copy()
        up[i] += h
        down[i] -= h
        g[i] = (f(up) - f(down)) / (2 * h)
    return g


def num_hess(grad, x, h=1e-5):
    """Each column is the change of the gradient along one input."""
    x = np.asarray(x, dtype=float)
    columns = []
    for j in range(x.size):
        up, down = x.copy(), x.copy()
        up[j] += h
        down[j] -= h
        columns.append((grad(up) - grad(down)) / (2 * h))
    return np.column_stack(columns)


def f(v):
    return v[0] ** 2 * v[1] + np.sin(v[1])


def grad(v):
    return np.array([2 * v[0] * v[1], v[0] ** 2 + np.cos(v[1])])


v = np.array([1.0, 2.0])
H = num_hess(grad, v)
values, vectors = np.linalg.eigh(H)
print("eigenvalues:", values.round(4))
h = 1e-3
for i in range(2):
    u = vectors[:, i]
    measured = (f(v + h * u) - 2 * f(v) + f(v - h * u)) / h ** 2
    print(f"along eigenvector {u.round(3)}: second derivative {measured:.4f}")
rng = np.random.default_rng(0)
directions = rng.normal(size=(1000, 2))
directions = directions / np.linalg.norm(directions, axis=1, keepdims=True)
curvatures = [u @ H @ u for u in directions]
print(f"along 1000 random directions: smallest {min(curvatures):.4f}, largest {max(curvatures):.4f}")
