"""Means add, even for dependent variables."""
import numpy as np

rng = np.random.default_rng(1)
x = rng.integers(1, 7, size=1_000_000).astype(float)
y = x ** 2
z = rng.integers(1, 7, size=1_000_000).astype(float)
print(f"E[3x + 2]: {(3 * x + 2).mean():.4f}   3 E[x] + 2: {3 * x.mean() + 2:.4f}")
print(f"x, y dependent:   E[x + y] {(x + y).mean():.4f}   sum {x.mean() + y.mean():.4f}")
print(f"x, z independent: E[x + z] {(x + z).mean():.4f}   sum {x.mean() + z.mean():.4f}")
