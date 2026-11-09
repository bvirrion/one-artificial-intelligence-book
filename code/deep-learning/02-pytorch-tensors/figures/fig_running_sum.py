"""Write the running-sum chart: the error of adding 0.1 repeatedly, in float32 and float64."""
import csv
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent.parent
OUT = HERE.parents[2] / "figdata" / "deep-learning" / HERE.name


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    n = 10_000_000
    total32 = np.cumsum(np.full(n, 0.1, dtype=np.float32), dtype=np.float32)
    total64 = np.cumsum(np.full(n, 0.1, dtype=np.float64), dtype=np.float64)
    points = np.unique(np.logspace(1, 7, 61).astype(int))
    with (OUT / "running_sum.csv").open("w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["n", "err32", "err64"])
        for k in points:
            exact = k * 0.1
            e32, e64 = abs(float(total32[k - 1]) - exact), abs(float(total64[k - 1]) - exact)
            out.writerow([k, f"{max(e32, 1e-16):.3e}", f"{max(e64, 1e-16):.3e}"])


if __name__ == "__main__":
    main()
