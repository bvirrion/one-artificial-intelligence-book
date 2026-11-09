"""Gradient descent: move each weight against its slope, by a factor."""
import numpy as np


def descend(grad, x, rate, steps):
    """Return the path of `steps` updates x <- x - rate * grad(x), starting point included."""
    path = [np.array(x, dtype=float)]
    for _ in range(steps):
        path.append(path[-1] - rate * grad(path[-1]))
    return np.array(path)


def bowl(k):
    """f(x, y) = (x^2 + k y^2) / 2: curvatures 1 and k. Returns f and its gradient."""
    return (lambda v: 0.5 * (v[..., 0] ** 2 + k * v[..., 1] ** 2)), (lambda v: np.array([v[0], k * v[1]]))


if __name__ == "__main__":
    f, grad = bowl(10)
    path = descend(grad, [10.0, 1.0], 0.15, 6)
    for t, v in enumerate(path):
        print(f"step {t}: x = {v[0]:8.4f}   y = {v[1]:8.4f}   f = {f(v):9.4f}")
