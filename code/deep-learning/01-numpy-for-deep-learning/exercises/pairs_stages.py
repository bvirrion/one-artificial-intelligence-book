"""Exercise 7: where the time of the difference form goes, and how much of the gap is memory."""
import time

import numpy as np

rng = np.random.default_rng(0)
x = rng.normal(size=(1000, 64))


def timed(f, *args):
    start = time.perf_counter()
    out = f(*args)
    return out, time.perf_counter() - start


def subtract():
    return x[:, None] - x[None, :]


diff, t_diff = timed(subtract)
square, t_sq = timed(np.square, diff)
_, t_sum = timed(np.sum, square, -1)
print(f"difference {t_diff:.3f} s, square {t_sq:.3f} s, sum {t_sum:.3f} s, bytes {diff.nbytes / 2**20:.0f} MiB")
del diff, square

xsmall = x[:, :8]
_, t_small = timed(lambda: ((xsmall[:, None] - xsmall[None, :]) ** 2).sum(axis=-1))
print(f"difference form, 8 features: {t_small:.3f} s")
y = x + 0.0
_, t_syrk = timed(lambda: x @ x.T)
_, t_mm = timed(lambda: x @ y.T)
print(f"x @ x.T: {t_syrk:.3f} s;  x @ y.T with y a copy of x: {t_mm:.3f} s")
block = 50
_, t_blocks = timed(lambda: [((x[i : i + block, None] - x[None, :]) ** 2).sum(axis=-1) for i in range(0, 1000, block)])
print(f"difference form by blocks of {block} rows: {t_blocks:.3f} s")
