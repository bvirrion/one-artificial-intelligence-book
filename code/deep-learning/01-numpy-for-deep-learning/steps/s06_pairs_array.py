import time
import tracemalloc

import numpy as np

rng = np.random.default_rng(0)
x = rng.normal(size=(1000, 64))
N = len(x)

start = time.perf_counter()
d2_loop = np.zeros((N, N))
for i in range(N):
    for j in range(N):
        d2_loop[i, j] = ((x[i] - x[j]) ** 2).sum()
print(f"two loops: {time.perf_counter() - start:.2f} s")
print("d2[0, :3] =", d2_loop[0, :3].round(2))


def by_difference():
    return ((x[:, None] - x[None, :]) ** 2).sum(axis=-1)


def by_expansion():
    sq = (x**2).sum(axis=1)
    return sq[:, None] + sq[None, :] - 2 * x @ x.T


for name, f in (("difference", by_difference), ("expansion", by_expansion)):
    tracemalloc.start()
    start = time.perf_counter()
    d2 = f()
    seconds = time.perf_counter() - start
    peak = tracemalloc.get_traced_memory()[1] / 2**20
    tracemalloc.stop()
    print(f"{name:10s} {seconds:.3f} s  peak {peak:5.0f} MiB  max gap to loop {np.abs(d2 - d2_loop).max():.1e}")
    roots = np.sqrt(d2)
    nans, on_diagonal = np.isnan(roots).sum(), np.isnan(np.diag(roots)).sum()
    print(f"           smallest entry {d2.min():.2e}, NaNs {nans}, on the diagonal {on_diagonal}")
