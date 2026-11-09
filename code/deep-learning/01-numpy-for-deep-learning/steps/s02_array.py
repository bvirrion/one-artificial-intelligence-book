import time

import numpy as np

rng = np.random.default_rng(0)
images = rng.random((4096, 64, 64))
print("batch", images.shape, images.dtype, f"{images.nbytes / 2**20:.0f} MiB")

start = time.perf_counter()
means = np.zeros(len(images))
for i in range(images.shape[0]):
    total = 0.0
    for j in range(images.shape[1]):
        for k in range(images.shape[2]):
            total += images[i, j, k]
    means[i] = total / (images.shape[1] * images.shape[2])
loop_s = time.perf_counter() - start
print(f"loop:  {loop_s:.3f} s")
print("first means", means[:3].round(4))

start = time.perf_counter()
fast = images.mean(axis=(1, 2))
array_s = time.perf_counter() - start
print(f"array: {array_s:.4f} s, {loop_s / array_s:.0f} times faster")
print("largest difference", np.abs(means - fast).max())
