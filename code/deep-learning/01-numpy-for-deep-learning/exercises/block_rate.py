"""Weekend problem: nanoseconds per pair of the expansion form, by the number of rows handled at once."""
import time

import numpy as np

rng = np.random.default_rng(0)
x = rng.normal(size=(4000, 64))
sq = (x**2).sum(axis=1)
y = x + 0.0
for block in (1, 10, 100, 1000, 4000):
    start = time.perf_counter()
    for i in range(0, len(x), block):
        d2 = sq[i : i + block, None] + sq[None, :] - 2 * x[i : i + block] @ y.T
        d2.argmin(axis=1)
    print(f"block {block:5d}: {(time.perf_counter() - start) / len(x) ** 2 * 1e9:6.1f} ns per pair")
