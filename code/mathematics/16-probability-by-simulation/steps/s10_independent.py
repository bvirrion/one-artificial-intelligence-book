"""Independence is a product test. Pairs can pass while the triple fails."""
import numpy as np

rng = np.random.default_rng(8)
n = 1_000_000
rolls = rng.integers(1, 7, size=(n, 2))
A = rolls[:, 0] % 2 == 0
B = rolls[:, 1] >= 5
C = rolls.sum(axis=1) >= 8
print(f"A, B:  P(both) {(A & B).mean():.4f}  product {A.mean() * B.mean():.4f}")
print(f"A, C:  P(both) {(A & C).mean():.4f}  product {A.mean() * C.mean():.4f}")

x = rng.integers(2, size=n) == 1
y = rng.integers(2, size=n) == 1
z = x ^ y
print(f"x, y:  P(both) {(x & y).mean():.4f}  product {x.mean() * y.mean():.4f}")
print(f"x, z:  P(both) {(x & z).mean():.4f}  product {x.mean() * z.mean():.4f}")
print(f"y, z:  P(both) {(y & z).mean():.4f}  product {y.mean() * z.mean():.4f}")
print(f"all three: P {(x & y & z).mean():.4f}  product {x.mean() * y.mean() * z.mean():.4f}")
