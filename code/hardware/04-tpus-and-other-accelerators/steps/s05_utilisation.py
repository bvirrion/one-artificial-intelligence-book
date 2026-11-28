"""Utilisation of a 128 x 128 array, weights in place, against the rows M of A in one pass: the
simulator's count against the closed form M / (M + 2n - 2)."""
import numpy as np
from systolic_array import SystolicArray

n = 128
rng = np.random.default_rng(0)
W = rng.standard_normal((n, n))
for M in (1, 8, 64, 256, 1024, 4096):
    array = SystolicArray(n)
    array.tile(rng.standard_normal((M, n)), W)
    c = array.counts
    print(f"M = {M:4d}: {c.beats:4d} beats, utilisation {c.utilisation:.3f}, "
          f"closed form {M / (M + 2 * n - 2):.3f}")
