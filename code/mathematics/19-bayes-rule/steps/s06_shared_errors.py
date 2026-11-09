"""The second test comes from the same lab: most false positives come from a trait that fools both."""
import numpy as np

rng = np.random.default_rng(2)
n = 10_000_000
ill = rng.random(n) < 0.001
trait = rng.random(n) < 0.008
first = np.where(ill, rng.random(n) < 0.99, trait | (rng.random(n) < 0.002))
second = np.where(ill, rng.random(n) < 0.99, trait | (rng.random(n) < 0.002))
healthy = ~ill
print(f"each test alone: false positive rate {first[healthy].mean():.4f} and {second[healthy].mean():.4f}")
print(f"P(second positive | first positive, healthy): {second[healthy & first].mean():.4f}")
odds = 0.001 / 0.999 * 99 * 99
print(f"the independent update says {odds / (1 + odds):.4f}")
both = first & second
print(f"the population says {(both & ill).sum() / both.sum():.4f}")
