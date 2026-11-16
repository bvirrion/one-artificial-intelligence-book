"""Exercise 6: the s09 vectors stored as int8 instead of float32: memory and recall at
10 of exact search."""
import numpy as np

rng = np.random.default_rng(0)  # the same stand-in vectors as s09
centres = rng.standard_normal((400, 64))
x = centres[rng.integers(0, 400, 40_000)] + 0.6 * rng.standard_normal((40_000, 64))
x /= np.linalg.norm(x, axis=1, keepdims=True)
queries = x[rng.choice(40_000, 500, replace=False)]
queries = queries + 0.3 * rng.standard_normal((500, 64))
truth = np.argsort(-queries @ x.T, axis=1)[:, :10]
for bits in (8, 6, 4):
    levels = 2 ** (bits - 1) - 1
    scale = np.abs(x).max(axis=0) / levels  # one scale per dimension
    codes = np.round(x / scale).astype(np.int8)
    found = np.argsort(-queries @ (codes * scale).T, axis=1)[:, :10]
    recall = np.mean([len(np.intersect1d(a, b)) / 10
                      for a, b in zip(found, truth, strict=True)])
    print(f"{bits} bits: {bits / 32:.3f} of float32's memory, recall at 10 {recall:.3f}")
