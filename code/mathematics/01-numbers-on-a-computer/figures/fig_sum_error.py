"""Chart data: the error of the float32 running sum of 1/k, largest terms first and smallest terms first."""
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent.parent
OUT = HERE.parents[2] / "figdata" / "mathematics" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)

N = 10_000_000
k32 = np.arange(1, N + 1, dtype=np.float32)
k64 = np.arange(1.0, N + 1.0)
up = np.cumsum(1 / k32).astype(np.float64) - np.cumsum(1 / k64)
down = np.cumsum((1 / k32)[::-1]).astype(np.float64) - np.cumsum((1 / k64)[::-1])

points = np.unique(np.logspace(0, np.log10(N), 61).astype(int))
with open(OUT / "sum_error.csv", "w", encoding="utf8") as f:
    f.write("terms,up,down\n")
    for n in points:
        # A zero error cannot be drawn on a log axis, so it is floored at 1e-9, below the chart.
        f.write(f"{n},{max(abs(up[n - 1]), 1e-9):.6e},{max(abs(down[n - 1]), 1e-9):.6e}\n")
