"""Inequalities: try every set of active constraints and keep the one that satisfies the KKT conditions."""
from itertools import combinations

import numpy as np

H, q = np.diag([2.0, 2.0]), np.array([-4.0, -2.0])     # f = (x - 2)^2 + (y - 1)^2 - 5, gradient H v + q
A, b = np.array([[1.0, 1.0], [-1.0, 0.0], [0.0, -1.0]]), np.array([2.0, 0.0, 0.0])   # A v <= b
NAMES = ("x + y <= 2", "x >= 0", "y >= 0")


def f(v):
    return (v[0] - 2) ** 2 + (v[1] - 1) ** 2


def kkt(sign=1.0):
    """For each active set S, solve grad f + sign * sum mu_i a_i = 0 with a_i v = b_i on S.
    Keep the point if it is feasible and every mu_i >= 0."""
    found = []
    for size in range(3):
        for active in combinations(range(3), size):
            s = list(active)
            k = np.zeros((2 + size, 2 + size))
            k[:2, :2], k[:2, 2:], k[2:, :2] = H, sign * A[s].T, A[s]
            solution = np.linalg.solve(k, np.concatenate([-q, b[s]]))
            v, mu = solution[:2], solution[2:]
            if np.all(A @ v <= b + 1e-9) and np.all(mu >= -1e-9):
                found.append((active, v, mu))
    return found


if __name__ == "__main__":
    for active, v, mu in kkt():
        print(f"active {[NAMES[i] for i in active]}: point {np.round(v, 4)}, mu {np.round(mu, 4)}, f = {f(v):.4f}")
