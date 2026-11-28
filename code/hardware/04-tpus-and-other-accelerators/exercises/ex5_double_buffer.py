"""Exercise 5: T tiles of compute c and load l beats: T (c + l) waiting, l + (T - 1) max(c, l) + c
double-buffered, against the simulator, for 4 tiles of a 128 x 128 array and 256 rows."""
import common  # noqa: F401
import numpy as np
from systolic_array import SystolicArray

rng = np.random.default_rng(0)
A, W = rng.standard_normal((256, 256)), rng.standard_normal((256, 256))
T, c = 4, 256 + 2 * 128 - 2
for load in (128, 510, 1000):
    sim = []
    for double in (False, True):
        array = SystolicArray(128)
        array.matmul(A, W, load_beats=load, double_buffer=double)
        sim.append(array.counts.beats)
    print(f"l = {load:4d}: waiting {T * (c + load):5d} (simulated {sim[0]}), double-buffered "
          f"{load + (T - 1) * max(c, load) + c:5d} (simulated {sim[1]})")
