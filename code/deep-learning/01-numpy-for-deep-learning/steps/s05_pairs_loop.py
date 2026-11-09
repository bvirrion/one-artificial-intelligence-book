import time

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
