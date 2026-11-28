"""Weights of K x N on a 128 x 128 array, for N around 128 and 256: the tiles, and the share of
the MACs spent on padding."""
import numpy as np
from systolic_array import SystolicArray

n, M, K = 128, 64, 128
rng = np.random.default_rng(0)
A = rng.standard_normal((M, K))
for N in (127, 128, 129, 192, 255, 256, 257):
    array = SystolicArray(n)
    C = array.matmul(A, rng.standard_normal((K, N)), load_beats=0)
    c = array.counts
    print(f"N = {N}: {-(-N // n)} tile(s), useful MACs {c.useful:7,d} of {c.busy:7,d} "
          f"busy cell-beats, {1 - c.useful / c.busy:5.1%} padding")
