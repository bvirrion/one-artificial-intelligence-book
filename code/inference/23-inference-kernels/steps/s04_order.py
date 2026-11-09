"""Add the same 4,096 float32 products in four orders and compare the sums."""

import numpy as np

i = np.arange(4096)
x = np.float32(0.001) * (i % 97).astype(np.float32)  # the C++ step's inputs, in float32
y = np.float32(0.002) * (i % 89).astype(np.float32)
products = x * y  # float32, as in the C++ dot


def in_order(values):  # one running sum, left to right, as the -O2 loop adds
    total = np.float32(0)
    for v in values:
        total = np.float32(total + v)
    return total


def lanes(values, k):  # k running sums, one for each lane, added at the end
    sums = [in_order(values[j::k]) for j in range(k)]
    return in_order(sums)


exact = sum(float(v) for v in products)  # each product exactly, summed in float64
for name, total in [
    ("left to right", in_order(products)),
    ("8 lanes", lanes(products, 8)),
    ("16 lanes", lanes(products, 16)),
    ("right to left", in_order(products[::-1])),
]:
    print(f"{name:14} {total:.7f}  off by {float(total) - exact:+.2e}")
print(f"{'float64':14} {exact:.7f}")
