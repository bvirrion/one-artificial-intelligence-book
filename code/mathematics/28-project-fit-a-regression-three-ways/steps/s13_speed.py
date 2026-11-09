"""Stage 7: speed. Time each fitter on synthetic problems, n rows by d columns, on one thread."""
import time

import numpy as np
from s01_fitters import fit_normal, fit_svd
from s02_sgd import fit_sgd
from scipy.linalg import solve_triangular


def fit_qr(x, y):
    q, r = np.linalg.qr(x)
    return solve_triangular(r, q.T @ y)


def seconds(fit, x, y, repeats=3):
    best = np.inf
    for _ in range(repeats):
        start = time.perf_counter()
        fit(x, y)
        best = min(best, time.perf_counter() - start)
    return best


if __name__ == "__main__":
    fitters = {"normal": fit_normal, "qr": fit_qr, "svd": fit_svd,
               "sgd 1 pass": lambda x, y: fit_sgd(x, y, rate=0.01, epochs=1, batch=100)}
    rng = np.random.default_rng(13)
    print(f"{'n x d':>15}" + "".join(f"{name:>12}" for name in fitters) + "   (milliseconds)")
    for n, d in ((1_000, 10), (10_000, 10), (100_000, 10), (1_000_000, 10), (100_000, 100)):
        x = rng.normal(size=(n, d))
        y = x @ np.ones(d) + rng.normal(size=n)
        times = {name: seconds(fit, x, y) for name, fit in fitters.items()}
        print(f"{n:>9,} x {d:<3}" + "".join(f"{1e3 * t:12.1f}" for t in times.values())
              + f"   svd/normal {times['svd'] / times['normal']:.0f}")
