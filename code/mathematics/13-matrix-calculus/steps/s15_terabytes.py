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


def bytes_of_jacobian(outputs, inputs):
    return outputs * inputs * 8


for n in (1_000, 1_000_000):
    print(f"width {n:>9}: Jacobian {bytes_of_jacobian(n, n) / 1e9:>10.3f} GB, a vector {n * 8 / 1e6:>6.3f} MB")
print("nothing above was allocated")
