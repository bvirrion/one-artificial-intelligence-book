"""Linearity as a property that a function has or lacks."""
import numpy as np

M = np.array([[2.0, 1.0], [0.5, 1.5]])
shift = np.array([1.0, -2.0])


def by_matrix(p):
    return M @ p


def translate(p):
    return p + shift


def squares(p):
    return p * p


def is_linear(f, trials=100):
    rng = np.random.default_rng(0)
    for _ in range(trials):
        a, b = rng.normal(size=2), rng.normal(size=2)
        t = rng.normal()
        if not np.allclose(f(a + b), f(a) + f(b)):
            return False
        if not np.allclose(f(t * a), t * f(a)):
            return False
    return True


for f in (by_matrix, translate, squares):
    print(f"{f.__name__:<10} f(0) = {f(np.zeros(2))}  linear: {is_linear(f)}")

a, b = np.array([1.0, 1.0]), np.array([2.0, 0.0])
print("translate(a + b)       =", translate(a + b))
print("translate(a) + translate(b) =", translate(a) + translate(b))
