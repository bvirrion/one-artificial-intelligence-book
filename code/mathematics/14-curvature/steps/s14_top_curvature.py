"""The largest curvature of a 1000-dimensional least squares, by power iteration on Hessian products."""
import numpy as np

rng = np.random.default_rng(2)
X = rng.normal(size=(1500, 1000))
y = rng.normal(size=1500)


def grad(w):
    return 2 * X.T @ (X @ w - y)


def hvp(w, v, h=1e-4):
    return (grad(w + h * v) - grad(w - h * v)) / (2 * h)


w = np.zeros(1000)
v = rng.normal(size=1000)
v = v / np.linalg.norm(v)
for step in range(1, 201):
    Hv = hvp(w, v)
    top = np.linalg.norm(Hv)
    v = Hv / top
    if step in (1, 10, 50, 200):
        print(f"step {step:>3}: {top:.3f}")
exact = np.linalg.eigvalsh(2 * X.T @ X)[-1]
print(f"eigvalsh: {exact:.3f}   gap: {abs(top - exact) / exact:.1e} of it")


def run(factor, steps=200):
    u = np.zeros(1000)
    for _ in range(steps):
        u = u - factor * grad(u)
    return ((X @ u - y) ** 2).sum()


start = (y ** 2).sum()
print(f"loss at the start: {start:.1f}")
print(f"factor 1.9 / top, 200 steps: {run(1.9 / top):.1f}")
print(f"factor 2.2 / top, 200 steps: {run(2.2 / top):.3g}")
