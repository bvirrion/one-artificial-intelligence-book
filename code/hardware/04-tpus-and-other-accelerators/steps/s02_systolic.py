"""Run the systolic array of systolic_array.py on a 4 x 4 x 4 product, then on 400 rows of A
against the same 4 x 4 weights."""
import numpy as np
from systolic_array import SystolicArray

rng = np.random.default_rng(0)
W = rng.standard_normal((4, 4))
for M in (4, 400):
    A = rng.standard_normal((M, 4))
    array = SystolicArray(4)
    C = array.tile(A, W)                    # one pass, weights already in place
    c = array.counts
    print(f"M = {M:3d}: {c.beats:3d} beats, {c.useful:5d} MACs on {c.cells} cells, "
          f"utilisation {c.utilisation:.2f}, largest error {np.abs(C - A @ W).max():.1e}")
