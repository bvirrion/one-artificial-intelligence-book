"""Newton's step on a function that is not a bowl goes to the nearest flat point, of any kind."""
import numpy as np

x = 0.3
print("minimise cos x, starting at 0.3: minima at pi, maximum at 0")
for step in range(5):
    print(f"  step {step}: x = {x:.6f}  cos x = {np.cos(x):.6f}")
    x = x - (-np.sin(x)) / (-np.cos(x))


def grad(v):
    return np.array([2 * v[0], 4 * v[1] * (v[1] ** 2 - 1)])


def hess(v):
    return np.array([[2.0, 0.0], [0.0, 12 * v[1] ** 2 - 4]])


v = np.array([0.5, 0.2])
print("x^2 + (y^2 - 1)^2, starting at (0.5, 0.2): minima at y = 1 and y = -1, saddle at 0")
for step in range(5):
    print(f"  step {step}: v = {v.round(6)}  |g| = {np.linalg.norm(grad(v)):.2e}")
    v = v - np.linalg.solve(hess(v), grad(v))
print("  Hessian eigenvalues there:", np.linalg.eigvalsh(hess(v)).round(3))
