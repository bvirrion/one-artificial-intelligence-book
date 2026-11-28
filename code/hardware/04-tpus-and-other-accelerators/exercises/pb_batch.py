"""Weekend problem: the smallest number of rows M at which an n x n array, weights in place,
reaches 90 % utilisation: closed form, then checked on the simulator; and with weights of width
n + 1, which need two tiles."""
import common  # noqa: F401
import numpy as np
from systolic_array import SystolicArray

rng = np.random.default_rng(0)
for n in (8, 32, 128):
    closed = 9 * (2 * n - 2)                             # M / (M + 2n - 2) >= 0.9
    for M in (closed - 1, closed):
        array = SystolicArray(n)
        array.tile(rng.standard_normal((M, n)), rng.standard_normal((n, n)))
        print(f"n = {n:3d}, M = {M:4d}: utilisation {array.counts.utilisation:.5f}")
    array = SystolicArray(n)
    array.matmul(rng.standard_normal((closed, n)), rng.standard_normal((n, n + 1)), load_beats=0)
    print(f"n = {n:3d}, M = {closed:4d}, weights {n} x {n + 1}: "
          f"utilisation {array.counts.utilisation:.5f}")
