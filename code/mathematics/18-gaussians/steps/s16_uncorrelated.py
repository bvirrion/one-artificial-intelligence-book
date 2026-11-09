"""Two Gaussians with zero covariance that are nowhere near independent."""
import numpy as np

rng = np.random.default_rng(14)
x = rng.normal(size=1_000_000)
sign = rng.choice([-1.0, 1.0], size=1_000_000)
y = sign * x
print(f"y: mean {y.mean():.4f}  variance {y.var():.4f}  within 1: {(np.abs(y) < 1).mean():.4f}")
print(f"Cov(x, y): {((x - x.mean()) * (y - y.mean())).mean():.4f}")
print(f"P(|y| > 2): {(np.abs(y) > 2).mean():.4f}")
print(f"P(|y| > 2 | |x| > 2): {(np.abs(y[np.abs(x) > 2]) > 2).mean():.4f}")
print(f"P(x + y = 0): {((x + y) == 0).mean():.4f}")
