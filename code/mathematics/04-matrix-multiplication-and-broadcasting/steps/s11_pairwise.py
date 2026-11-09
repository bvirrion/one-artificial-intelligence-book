"""Every pairwise distance: a double loop, then a new axis."""
import time

import numpy as np

rng = np.random.default_rng(4)
X = rng.normal(size=(800, 16))
n = len(X)

start = time.perf_counter()
loop = np.zeros((n, n))
for i in range(n):
    for j in range(n):
        loop[i, j] = np.sqrt(np.sum((X[i] - X[j]) ** 2))
loop_time = time.perf_counter() - start

start = time.perf_counter()
gap = X[:, None, :] - X[None, :, :]
fast = np.sqrt((gap ** 2).sum(axis=-1))
fast_time = time.perf_counter() - start

print("X[:, None, :] has shape", X[:, None, :].shape)
print("X[None, :, :] has shape", X[None, :, :].shape)
print("gap has shape", gap.shape)
print("largest difference:", np.abs(loop - fast).max())
print(f"loop {loop_time:.2f} s, broadcast {fast_time:.4f} s, ratio {loop_time / fast_time:.0f}")
