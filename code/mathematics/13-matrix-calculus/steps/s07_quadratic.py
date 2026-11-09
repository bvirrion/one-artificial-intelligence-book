"""Jacobians, always checked against nudging."""
import numpy as np


def num_jac(f, x, h=1e-5):
    """m by n: row i is output i, column j is input j."""
    x = np.asarray(x, dtype=float)
    columns = []
    for j in range(x.size):
        up = x.copy()
        down = x.copy()
        up[j] += h
        down[j] -= h
        columns.append((f(up) - f(down)) / (2 * h))
    return np.column_stack(columns)


def quad(x):
    return x @ A @ x


rng = np.random.default_rng(0)
x = rng.normal(size=3)
for name, A in (("symmetric", np.array([[2.0, 1.0, 0.0], [1.0, 3.0, 1.0], [0.0, 1.0, 4.0]])),
                ("general", np.array([[2.0, 5.0, 0.0], [1.0, 3.0, -4.0], [7.0, 1.0, 4.0]]))):
    nudged = num_jac(quad, x)[0]
    print(name)
    print("  nudging:     ", nudged.round(6))
    print("  2 A x:       ", (2 * A @ x).round(6), " gap", np.abs(2 * A @ x - nudged).max().round(6))
    print("  (A + A.T) x: ", ((A + A.T) @ x).round(6), " gap", np.abs((A + A.T) @ x - nudged).max().round(6))
