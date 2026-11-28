"""Exercise 1: beats of one pass of a 4 x 4 array, weights in place, against the rows M of A."""
import common  # noqa: F401
import numpy as np
from systolic_array import SystolicArray

rng = np.random.default_rng(0)
W = rng.standard_normal((4, 4))
for M in (1, 2, 3, 4, 5, 8):
    array = SystolicArray(4)
    array.tile(rng.standard_normal((M, 4)), W)
    print(f"M = {M}: {array.counts.beats:2d} beats, {array.counts.useful:3d} MACs")
