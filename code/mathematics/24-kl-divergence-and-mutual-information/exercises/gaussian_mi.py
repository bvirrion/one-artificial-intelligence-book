import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))

import numpy as np  # noqa: E402
from s09_lags import mutual_information  # noqa: E402

rng = np.random.default_rng(6)
n = 200_000


def bins(v, k):
    edges = np.quantile(v, np.linspace(0, 1, k + 1)[1:-1])
    return np.searchsorted(edges, v)


for rho in (0.3, 0.6, 0.9):
    x = rng.normal(size=n)
    y = rho * x + np.sqrt(1 - rho ** 2) * rng.normal(size=n)
    est = "   ".join(f"{k} bins {mutual_information(bins(x, k), bins(y, k), k):.4f}" for k in (4, 16, 64))
    print(f"rho = {rho}: formula {-0.5 * np.log2(1 - rho ** 2):.4f}   {est}")
