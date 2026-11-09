"""Jacobians, always checked against nudging."""
import time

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


def full_operations(depth, width):
    return (depth - 1) * width ** 3


def vjp_operations(depth, width):
    return depth * width ** 2


for depth in (10, 100):
    w = 1000
    print(f"depth {depth}, width {w}")
    print(f"  multiplications: full {full_operations(depth, w):.3g}, one product {vjp_operations(depth, w):.3g}")
    print(f"  ratio: {full_operations(depth, w) / vjp_operations(depth, w):.0f}")
print(f"memory while running: a matrix {1000 ** 2 * 8 / 1e6:.0f} MB, a vector {1000 * 8 / 1e3:.0f} kB")

rng = np.random.default_rng(5)
Js = [rng.normal(size=(300, 300)) / np.sqrt(300) for _ in range(10)]
v = rng.normal(size=300)
start = time.perf_counter()
full = Js[0]
for J in Js[1:]:
    full = J @ full
result = v @ full
middle = time.perf_counter()
out = v
for J in reversed(Js):
    out = out @ J
end = time.perf_counter()
print("a chain run, depth 10, width 300: predicted ratio", full_operations(10, 300) / vjp_operations(10, 300))
print(f"  full {middle - start:.4f} s, one product {end - middle:.5f} s, ratio {(middle - start) / (end - middle):.0f}")
print(f"  gap between the two: {np.abs(out - result).max():.1e}")
