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

stuck = np.nonzero(up[1:] == up[:-1])[0][0] + 2
print("first k whose term changes nothing:", stuck)
print("running sum there:", up[stuck - 1], "and at the end:", up[-1])
print("true partial sum there:", math.fsum(1 / np.arange(1.0, stuck + 1.0)))
print("gap there:", np.spacing(up[stuck - 1]), "term:", terms[stuck - 1])

half_eps = np.finfo(np.float32).eps / 2
exact_terms = 1 / np.arange(1.0, 10_000_001.0)
print("k going up:   error", abs(float(up[-1]) - true),
      "bound", half_eps * np.sum(np.cumsum(exact_terms)))
print("k going down: error", abs(float(down[-1]) - true),
      "bound", half_eps * np.sum(np.cumsum(exact_terms[::-1])))
