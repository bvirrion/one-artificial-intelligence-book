"""Exercise 4: the upper end of a uniform, estimated three ways."""
import numpy as np

rng = np.random.default_rng(24)
theta, n = 10.0, 9
x = rng.uniform(0, theta, size=(400_000, n))
estimates = {
    "the maximum": x.max(axis=1),
    "(n + 1) / n times the maximum": x.max(axis=1) * (n + 1) / n,
    "twice the mean": 2 * x.mean(axis=1),
}
print(f"theta * n / (n + 1) = {theta * n / (n + 1):.4f}")
for name, est in estimates.items():
    print(f"{name:>30}: mean {est.mean():.4f}   mean squared error {((est - theta) ** 2).mean():.4f}")
