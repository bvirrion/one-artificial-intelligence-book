"""Correlation by construction, and the matrix that records it."""
import numpy as np

rng = np.random.default_rng(5)
n = 1_000_000
rho = 0.8
x1 = rng.normal(size=n)
z = rng.normal(size=n)
x2 = rho * x1 + np.sqrt(1 - rho ** 2) * z
print(f"x2: mean {x2.mean():.4f}  variance {x2.var():.4f}")
print("sample covariance:")
print(np.cov(x1, x2).round(4))
print(f"among rows with x1 near 1: mean of x2 {x2[np.abs(x1 - 1) < 0.02].mean():.4f}  (rho * 1 = {rho})")
