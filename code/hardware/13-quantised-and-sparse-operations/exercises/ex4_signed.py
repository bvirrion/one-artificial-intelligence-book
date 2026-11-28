"""Signed activations on an unsigned-by-signed instruction: x in int8 is shifted by 128 into
uint8, the dot product is taken, and 128 times the sum of the weights is subtracted again. In
numpy, with vpdpbusd's arithmetic (groups of four products into int32), against the exact sum,
for 1,000 random rows of 4,096 weights. Exact."""
import numpy as np

g = np.random.default_rng(0)
w = g.integers(-127, 128, (1000, 4096))
x = g.integers(-128, 128, 4096)
exact = w @ x
shifted = x + 128                                      # 0 to 255: an unsigned byte
dot = (w.reshape(1000, -1, 4) * shifted.reshape(-1, 4)).sum(axis=2).sum(axis=1)
correction = 128 * w.sum(axis=1)                       # computed once per row, offline
print(f"shifted products {dot.min():,d} to {dot.max():,d}; all within int32:"
      f" {bool(np.all(np.abs(dot) < 2**31))}")
print(f"after the correction, equal to the exact sums in {np.sum(dot - correction == exact)} of"
      " 1000 rows")
