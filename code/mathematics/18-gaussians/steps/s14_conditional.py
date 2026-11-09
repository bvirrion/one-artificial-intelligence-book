"""A conditional of a Gaussian: the formula, against rows filtered to a thin slice."""
import numpy as np

mu = np.array([1.0, -1.0])
S = np.array([[2.0, 1.2], [1.2, 1.0]])
rng = np.random.default_rng(12)
x = rng.multivariate_normal(mu, S, size=4_000_000)
print("  b     rows   mean of x1  formula   variance  formula")
for b in (-2.0, -1.0, 0.0):
    keep = x[np.abs(x[:, 1] - b) < 0.02, 0]
    mean = mu[0] + S[0, 1] / S[1, 1] * (b - mu[1])
    variance = S[0, 0] - S[0, 1] ** 2 / S[1, 1]
    print(f"{b:>4} {keep.size:>7}  {keep.mean():>9.4f}  {mean:>8.4f}  {keep.var():>8.4f}  {variance:>7.4f}")
X = np.column_stack([np.ones(len(x)), x[:, 1]])
line = np.linalg.lstsq(X, x[:, 0], rcond=None)[0]
print(f"the least-squares line of x1 on x2: intercept {line[0]:.4f}, slope {line[1]:.4f}")
slope = S[0, 1] / S[1, 1]
print(f"the formula's line:                 intercept {mu[0] - slope * mu[1]:.4f}, slope {slope:.4f}")
