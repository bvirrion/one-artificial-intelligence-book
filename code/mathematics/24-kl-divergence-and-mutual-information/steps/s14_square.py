"""y = x squared: no correlation, plenty of information."""
import numpy as np
from s09_lags import mutual_information

rng = np.random.default_rng(14)
x = rng.uniform(-1, 1, 100_000)
y = x ** 2


def bins(v, k=20):
    return np.minimum(((v - v.min()) / (v.max() - v.min()) * k).astype(int), k - 1)


print(f"correlation: {np.corrcoef(x, y)[0, 1]:.4f}")
print(f"mutual information, 20 bins each: {mutual_information(bins(x), bins(y), 20):.4f} bits")
print(f"same, y shuffled: {mutual_information(bins(x), bins(rng.permutation(y)), 20):.4f} bits")
