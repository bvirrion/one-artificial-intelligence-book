"""Two sensors, independent given the cause, and not independent without it."""
import numpy as np

rng = np.random.default_rng(10)
n = 2_000_000
fire = rng.random(n) < 0.05
rate = np.where(fire, 0.9, 0.1)
one = rng.random(n) < rate
two = rng.random(n) < rate
print(f"overall:   P(both) {(one & two).mean():.4f}  product {one.mean() * two.mean():.4f}")
for name, keep in (("given fire", fire), ("given none", ~fire)):
    a, b = one[keep], two[keep]
    print(f"{name}: P(both) {(a & b).mean():.4f}  product {a.mean() * b.mean():.4f}")
print(f"P(two | one) {two[one].mean():.4f}  against P(two) {two.mean():.4f}")
