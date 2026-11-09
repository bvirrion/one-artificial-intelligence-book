"""Exercise 7: among all least squares solutions, the pseudo-inverse's is the shortest."""
import numpy as np

rng = np.random.default_rng(0)
X = rng.normal(size=(10, 5))
X[:, 4] = X[:, 0] + X[:, 1]
y = rng.normal(size=10)
w = np.linalg.pinv(X) @ y
_, _, Vh = np.linalg.svd(X)
null = Vh[-1]
print("X @ null, largest:", np.abs(X @ null).max())
print("w dot null:", abs(w @ null))
for t in (0.0, 0.5, -2.0):
    o = w + t * null
    print(f"t = {t}: residual {np.linalg.norm(y - X @ o):.6f}, length {np.linalg.norm(o):.6f}")
