"""The DFT by a matrix product against the FFT: operations counted and time on this laptop."""
import time

import numpy as np


def best_time(f, repeat):
    times = []
    for _ in range(repeat):
        start = time.perf_counter()
        f()
        times.append(time.perf_counter() - start)
    return min(times)


rng = np.random.default_rng(0)
print("     n   n^2 mult   n log2 n   matrix (ms)   FFT (ms)   ratio")
for n in (256, 1024, 4096):
    k = np.arange(n)
    W = np.exp(-2j * np.pi * np.outer(k, k) / n)  # built once, not timed
    x = rng.standard_normal(n) + 0j
    slow = best_time(lambda W=W, x=x: W @ x, 20)
    fast = best_time(lambda x=x: np.fft.fft(x), 200)
    print(f"{n:6d} {n * n:10,d} {n * int(np.log2(n)):10,d}"
          f" {1e3 * slow:12.3f} {1e3 * fast:10.4f}"
          f" {slow / fast:7.0f}")
    del W
