"""Exercise 3: weights of 129 x 129 on a 128 x 128 array, and weights of 128 x 128 split as
129 + 127; the padding of each."""
import common  # noqa: F401
import numpy as np
from systolic_array import SystolicArray

rng = np.random.default_rng(0)
for K, N in ((128, 128), (129, 128), (128, 129), (129, 129), (127, 127)):
    array = SystolicArray(128)
    A = rng.standard_normal((32, K))
    array.matmul(A, rng.standard_normal((K, N)), load_beats=0)
    c = array.counts
    print(f"{K} x {N}: {c.busy // (32 * 128 * 128)} tile(s), {1 - c.useful / c.busy:5.1%} padding")
