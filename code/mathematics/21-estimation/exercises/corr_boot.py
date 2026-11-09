"""Exercise 6: the bootstrap standard error of a correlation, against new samples."""
import numpy as np

rng = np.random.default_rng(26)
cov = [[1.0, 0.6], [0.6, 1.0]]
xy = rng.multivariate_normal([0, 0], cov, size=40)
idx = rng.integers(0, 40, size=(5_000, 40))
boot = np.array([np.corrcoef(xy[i].T)[0, 1] for i in idx])
fresh = np.array([np.corrcoef(rng.multivariate_normal([0, 0], cov, size=40).T)[0, 1] for _ in range(20_000)])
r = np.corrcoef(xy.T)[0, 1]
print(f"sample correlation: {r:.4f}")
print(f"bootstrap standard error: {boot.std():.4f}")
print(f"spread over new samples: {fresh.std():.4f}")
print(f"(1 - r^2) / sqrt(n - 1) at r = 0.6: {(1 - 0.36) / np.sqrt(39):.4f}")
