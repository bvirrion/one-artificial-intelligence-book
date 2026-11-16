"""Exercise 4: Eigen's loss D(y, y*) = mean(d^2) - lambda mean(d)^2, d = log y - log y*, for a
prediction and the same prediction times k: invariant for lambda = 1 only."""
import numpy as np

rng = np.random.default_rng(0)
truth = rng.uniform(1.5, 9.0, (32, 32))
pred = truth * np.exp(rng.normal(0, 0.1, truth.shape))


def loss(y, lam):
    d = np.log(y) - np.log(truth)
    return np.mean(d ** 2) - lam * np.mean(d) ** 2


for lam in (0.0, 0.5, 1.0):
    vals = [loss(k * pred, lam) for k in (0.5, 1.0, 2.0)]
    print(f"lambda {lam}: prediction x 0.5, 1, 2: " + ", ".join(f"{v:.4f}" for v in vals))
