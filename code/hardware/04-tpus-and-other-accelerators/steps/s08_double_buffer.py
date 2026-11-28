"""Four tiles of weights on a 128 x 128 array, for 256 rows of A: the beats when the array waits
for each tile, and when the next tile loads while this one computes."""
import numpy as np
from systolic_array import SystolicArray

rng = np.random.default_rng(0)
A, W = rng.standard_normal((256, 256)), rng.standard_normal((256, 256))
for load in (128, 510, 1000):
    beats = []
    for double in (False, True):
        array = SystolicArray(128)
        array.matmul(A, W, load_beats=load, double_buffer=double)
        beats.append(array.counts.beats)
    print(f"load {load:4d} beats a tile: waiting {beats[0]:5,d} beats, double-buffered "
          f"{beats[1]:5,d}, saved {1 - beats[1] / beats[0]:4.0%}")
