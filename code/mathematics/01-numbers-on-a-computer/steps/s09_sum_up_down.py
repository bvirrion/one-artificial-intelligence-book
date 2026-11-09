import math

import numpy as np

k = np.arange(1, 10_000_001, dtype=np.float32)
terms = 1 / k
up = np.cumsum(terms)
down = np.cumsum(terms[::-1])
print("dtype of the sums:", up.dtype)
print("k going up:  ", up[-1])
print("k going down:", down[-1])
true = math.fsum(1 / np.arange(1.0, 10_000_001.0))
print("true sum:    ", true)
print("exact sum of the float32 terms:", math.fsum(terms.tolist()))
