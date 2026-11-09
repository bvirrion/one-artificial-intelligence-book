"""E[XY] factors for independent variables only."""
import numpy as np

rng = np.random.default_rng(2)
x = rng.integers(1, 7, size=1_000_000).astype(float)
z = rng.integers(1, 7, size=1_000_000).astype(float)
print(f"independent: E[xz] {(x * z).mean():.4f}   E[x] E[z] {x.mean() * z.mean():.4f}")
print(f"dependent:   E[xx] {(x * x).mean():.4f}   E[x] E[x] {x.mean() * x.mean():.4f}  (exact 91/6 and 49/4)")
a = rng.normal(size=1_000_000)
b = rng.normal(size=1_000_000)
print(f"independent and mean 0: E[ab] {(a * b).mean():.4f}")
