"""The point of the unit circle nearest to (2, 0), found by solving grad L = 0 with a root finder."""
import numpy as np
from scipy.optimize import fsolve


def distance2(v):
    return (v[0] - 2) ** 2 + v[1] ** 2


def stationary(z):
    """grad f = lam grad g, and the constraint: x^2 + y^2 = 1."""
    x, y, lam = z
    return [2 * (x - 2) - lam * 2 * x, 2 * y - lam * 2 * y, x ** 2 + y ** 2 - 1]


for start in ([0.5, 0.5, 0.0], [-1.0, 0.5, 0.0]):
    x, y, lam = np.round(fsolve(stationary, start), 4) + 0.0
    print(f"from {start}: stationary point ({x:+.4f}, {y:+.4f}), lambda {lam:+.4f}, "
          f"squared distance {distance2([x, y]):.4f}")
