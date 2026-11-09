import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))

import numpy as np  # noqa: E402
from s11_rosenbrock import f, grad  # noqa: E402


def hessian(v):
    return np.array([[2 - 400 * (v[1] - 3 * v[0] ** 2), -400 * v[0]], [-400 * v[0], 200.0]])


v, steps, evaluations = np.array([-1.2, 1.0]), 0, 0
while f(v) >= 1e-8:
    d = np.linalg.solve(hessian(v), grad(v))
    if grad(v) @ d <= 0:
        d = grad(v)
    rate = 1.0
    while f(v - rate * d) > f(v) - 1e-4 * rate * (grad(v) @ d):
        rate, evaluations = rate / 2, evaluations + 1
    v, steps, evaluations = v - rate * d, steps + 1, evaluations + 1
print(f"Newton with backtracking: {steps} steps, {evaluations} evaluations of f, at {np.round(v, 6)}")
print(f"curvatures at the minimum: {np.round(np.linalg.eigvalsh(hessian(np.array([1.0, 1.0]))), 3)}")
