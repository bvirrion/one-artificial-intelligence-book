import time

import numpy as np
from s05_noise import rbf

if __name__ == "__main__":
    rng = np.random.default_rng(0)
    sizes, seconds = (500, 1000, 2000, 4000, 8000), []
    for n in sizes:
        x = np.sort(rng.uniform(0, n / 10, n))
        K = rbf(x, x) + 0.01 * np.eye(n)
        runs = []
        for _ in range(3):
            start = time.perf_counter()
            np.linalg.cholesky(K)
            runs.append(time.perf_counter() - start)
        seconds.append(np.median(runs))
        print(f"n = {n:4d}: Cholesky {seconds[-1]:.3f} s, median of 3")
    slope = np.polyfit(np.log(sizes), np.log(seconds), 1)[0]
    last = np.log2(seconds[-1] / seconds[-2])
    print(f"slope of log time against log n: {slope:.2f}; from 4000 to 8000 alone: {last:.2f}")
