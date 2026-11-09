"""Near a saddle, the gradient is small and the loss is far from any minimum."""
import numpy as np


def f(v):
    return v[0] ** 2 + (v[1] ** 2 - 1) ** 2


def grad(v):
    return np.array([2 * v[0], 4 * v[1] * (v[1] ** 2 - 1)])


v = np.array([1.0, 1e-6])
stopped = False
for step in range(61):
    g = np.linalg.norm(grad(v))
    if g < 0.05 and not stopped:
        print(f"a loop that stops at |g| < 0.05 stops here, step {step}: f = {f(v):.6f}")
        stopped = True
    if step % 10 == 0:
        print(f"step {step:>2}: f = {f(v):.6f}  |g| = {g:.2e}  y = {v[1]:.2e}")
    v = v - 0.1 * grad(v)
print("the minima are at y = 1 and y = -1, where f = 0")
print("the Hessian at the origin:", np.linalg.eigvalsh(np.array([[2.0, 0.0], [0.0, -4.0]])))
