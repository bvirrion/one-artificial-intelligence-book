"""Mutual information between letters drawn independently: the true value is 0."""
import numpy as np
from s09_lags import mutual_information

rng = np.random.default_rng(10)
k = 26
print("     N    measured   (k-1)^2 / (2 N ln 2)")
for n in (100, 300, 1_000, 3_000, 10_000, 30_000, 100_000):
    values = [mutual_information(rng.integers(0, k, n), rng.integers(0, k, n), k) for _ in range(20)]
    print(f"{n:>6}    {np.mean(values):.4f}     {(k - 1) ** 2 / (2 * n * np.log(2)):.4f}")
