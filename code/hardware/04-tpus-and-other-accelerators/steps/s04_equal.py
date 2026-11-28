"""The array against numpy on 50 random shapes, tiled over an 8 x 8 array: the largest error."""
import numpy as np
from systolic_array import SystolicArray

rng = np.random.default_rng(1)
worst = 0.0
for _ in range(50):
    M, K, N = rng.integers(1, 30, size=3)
    A, W = rng.standard_normal((M, K)), rng.standard_normal((K, N))
    C = SystolicArray(8).matmul(A, W)
    worst = max(worst, np.abs(C - A @ W).max() / max(1.0, np.abs(A @ W).max()))
print(f"50 shapes from 1 x 1 x 1 to 29 x 29 x 29: largest relative error {worst:.1e}")
