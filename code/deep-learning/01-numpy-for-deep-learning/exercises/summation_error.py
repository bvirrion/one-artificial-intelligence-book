"""Exercise 6: which sum is closest to the exact one? A running sum or a.sum(), against math.fsum, at three seeds."""
import math

import numpy as np

for seed in (0, 1, 2):
    rng = np.random.default_rng(seed)
    for dtype in (np.float64, np.float32):
        a = rng.random(1_000_000).astype(dtype)
        exact = math.fsum(a.tolist())
        total = dtype(0)
        for value in a:
            total = dtype(total + value)
        running, pairwise = abs(float(total) - exact), abs(float(a.sum()) - exact)
        name = dtype.__name__
        print(f"seed {seed} {name}: running {running:.3e}  a.sum() {pairwise:.3e}  ratio {running / pairwise:.0f}")
