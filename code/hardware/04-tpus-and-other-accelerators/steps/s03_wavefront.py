"""Which cells of a 4 x 4 array hold a row of A at each beat of a 4 x 4 x 4 product: the
diagonal wavefronts of filling and draining."""
import numpy as np
from systolic_array import SystolicArray

rng = np.random.default_rng(0)
trace = []
SystolicArray(4, trace=trace).tile(rng.standard_normal((4, 4)), rng.standard_normal((4, 4)))
for t, busy in enumerate(trace):
    rows = ["".join("#" if b else "." for b in row) for row in busy]
    print(f"beat {t:2d}: {' '.join(rows)}   {int(busy.sum()):2d} of 16 busy")
