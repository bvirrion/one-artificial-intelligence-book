"""One table with two columns, two reports. These numbers are invented for the example."""
import numpy as np

before = np.array([200.0, 400.0])
after = np.array([400.0, 200.0])
print("the rows:", before, after)
print(f"the mean of the ratios: {(after / before).mean():.2f}")
print(f"the ratio of the means: {after.mean() / before.mean():.2f}")

rng = np.random.default_rng(3)
x = rng.uniform(1, 3, size=1_000_000)
print(f"E[1/x] {(1 / x).mean():.4f}   1/E[x] {1 / x.mean():.4f}")
print(f"E[x^2] {(x ** 2).mean():.4f}   E[x]^2 {x.mean() ** 2:.4f}")
