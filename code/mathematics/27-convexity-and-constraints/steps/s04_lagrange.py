"""Minimise f(x, y) = (x - 3)^2 + 2 (y - 2)^2 on the line x + y = c: by substitution, by Lagrange, by scipy."""
import numpy as np
from scipy.optimize import minimize


def f(v):
    return (v[0] - 3) ** 2 + 2 * (v[1] - 2) ** 2


def lagrange(c):
    """grad f = lam * grad g and x + y = c: three linear equations in x, y, lam."""
    a = np.array([[2.0, 0.0, -1.0], [0.0, 4.0, -1.0], [1.0, 1.0, 0.0]])
    return np.linalg.solve(a, np.array([6.0, 8.0, c]))


if __name__ == "__main__":
    xs = np.linspace(-5, 5, 1_000_001)
    best = xs[np.argmin(f(np.array([xs, 2 - xs])))]
    print(f"substitution y = 2 - x, searched on a grid: x = {best:.4f}, y = {2 - best:.4f}")
    x, y, lam = lagrange(2.0)
    print(f"Lagrange: x = {x:.4f}, y = {y:.4f}, lambda = {lam:.4f}, f = {f([x, y]):.4f}")
    print(f"grad f = {np.array([2 * (x - 3), 4 * (y - 2)])}, grad g = [1. 1.]: parallel")
    result = minimize(f, [0.0, 0.0], constraints={"type": "eq", "fun": lambda v: v[0] + v[1] - 2})
    print(f"scipy.optimize.minimize: x = {result.x[0]:.4f}, y = {result.x[1]:.4f}, f = {result.fun:.4f}")
