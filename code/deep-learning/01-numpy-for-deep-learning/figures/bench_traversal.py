"""Measured data for the traversal chart: nanoseconds per element, by rows and by columns, for a range of sizes.

Not run by tools/figdata.sh, as its digits depend on the machine and on its load.
"""
import csv
import os
import platform
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent.parent
OUT = HERE.parents[2] / "figdata" / "deep-learning" / HERE.name
SIZES = [64, 128, 256, 512, 1024, 2048, 4096, 8192]


def best_ns(fn, n):
    times = []
    for _ in range(max(3, 4096 // n)):
        start = time.perf_counter()
        fn()
        times.append(time.perf_counter() - start)
    return min(times) / n**2 * 1e9


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    with (OUT / "measured_traversal.csv").open("w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["n", "rows", "columns"])
        for n in SIZES:
            a = rng.random((n, n))
            rows = best_ns(lambda a=a, n=n: [a[i, :].sum() for i in range(n)], n)
            cols = best_ns(lambda a=a, n=n: [a[:, j].sum() for j in range(n)], n)
            out.writerow([n, f"{rows:.3f}", f"{cols:.3f}"])
            del a
    (OUT / "measured_traversal.meta").write_text(
        f"machine {platform.processor() or platform.machine()}; "
        f"OMP_NUM_THREADS={os.environ.get('OMP_NUM_THREADS')}; numpy {np.__version__}\n", encoding="utf8")


if __name__ == "__main__":
    main()
