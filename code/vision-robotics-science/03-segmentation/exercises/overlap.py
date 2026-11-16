"""Exercise 3: how many kernel taps of a transposed convolution land on each output pixel, in one
dimension, for kernel k and stride s; even exactly when s divides k."""
import numpy as np

for k, s in [(3, 2), (4, 2), (5, 2), (12, 8), (16, 8)]:
    hits = np.zeros(8 * s + k)
    for i in range(8):                              # eight input cells
        hits[i * s:i * s + k] += 1
    inner = hits[k:-k]
    print(f"kernel {k:2d}, stride {s}: taps per inner pixel {sorted({int(v) for v in inner})},"
          f" even {inner.min() == inner.max()}, k % s = {k % s}")
