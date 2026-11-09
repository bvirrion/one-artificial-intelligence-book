"""The Hessian times a vector, from two gradients, with no Hessian."""
import numpy as np

rng = np.random.default_rng(1)
X = rng.normal(size=(60, 40))
y = rng.normal(size=60)


def grad(w):
    return 2 * X.T @ (X @ w - y)


def hvp(w, v, h=1e-4):
    return (grad(w + h * v) - grad(w - h * v)) / (2 * h)


w = rng.normal(size=40)
v = rng.normal(size=40)
H = 2 * X.T @ X
print("gap to H v:", np.abs(hvp(w, v) - H @ v).max())
print("gradients needed: 2 for one product,", 2 * 40, "for the whole H by differences")
print(f"at 1e6 weights: 2 gradients, or {2 * 10 ** 6:,} gradients and {(10 ** 6) ** 2 * 8 / 1e12:.0f} TB for H")
