import time

import numpy as np

a64 = np.random.default_rng(0).random((1000, 1000))
a32 = a64.astype(np.float32)
for a in (a64, a32):
    start = time.perf_counter()
    for _ in range(5):
        product = a @ a
    seconds = (time.perf_counter() - start) / 5
    print(f"{a.dtype}: {a.nbytes / 2**20:.1f} MiB, one matmul {seconds:.3f} s, result {product.dtype}")

for dtype in (np.float32, np.float64):
    info = np.finfo(dtype)
    limit = 2 ** (info.nmant + 1)
    print(f"{dtype.__name__}: eps {info.eps:.2e}, {limit} + 1 = {int(dtype(limit) + dtype(1))}")
