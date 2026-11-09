"""Exercise 8: Q(s, a) = -(a - 2s)^2, s ~ Normal(0, 1), policy mean theta * s with theta = 1.

The deterministic gradient E[dQ/da * s] against the score-function gradient E[Q (a - theta s) s / sigma^2] with
a ~ Normal(theta s, sigma^2): mean and standard deviation of each estimate over 1,000 batches of 100 states."""
import numpy as np

theta, rng = 1.0, np.random.default_rng(0)
s = rng.normal(size=(1000, 100))
print(f"true gradient -2 (theta - 2) = {-2 * (theta - 2):.3f}")
deterministic = (-2 * (theta * s - 2 * s) * s).mean(1)
print(f"deterministic      : mean {deterministic.mean():7.3f}, sd {deterministic.std():7.3f}")
for sigma in (1.0, 0.1, 0.01):
    a = theta * s + sigma * rng.normal(size=s.shape)
    score = (-((a - 2 * s) ** 2) * (a - theta * s) * s / sigma**2).mean(1)
    print(f"score, sigma {sigma:4.2f}: mean {score.mean():7.3f}, sd {score.std():7.3f}")
