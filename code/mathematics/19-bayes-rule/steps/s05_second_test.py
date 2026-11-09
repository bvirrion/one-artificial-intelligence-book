"""A second positive, from a test whose errors are independent of the first, given the truth."""
import numpy as np

ratio = 99.0
odds = 0.001 / 0.999 * ratio * ratio
print(f"by the odds form: {odds / (1 + odds):.4f}")

rng = np.random.default_rng(1)
n = 10_000_000
ill = rng.random(n) < 0.001
first = np.where(ill, rng.random(n) < 0.99, rng.random(n) < 0.01)
second = np.where(ill, rng.random(n) < 0.99, rng.random(n) < 0.01)
both = first & second
print(f"simulated: {both.sum()} people with two positives, {(both & ill).mean() / both.mean():.4f} of them ill")
