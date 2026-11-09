import numpy as np
from s04_hinge import clouds
from s05_smo_core import smo, weights

X, y = clouds()
alpha, b, _ = smo(X @ X.T, y, C=1.0)
w = weights(alpha, y, X)
keep = alpha > 1e-6
print("rows", len(y), " support vectors", int(keep.sum()))
alpha2, b2, _ = smo(X[keep] @ X[keep].T, y[keep], C=1.0)
w2 = weights(alpha2, y[keep], X[keep])
print("all rows     w", np.round(w, 3), " b", round(b, 3))
print("those alone  w", np.round(w2, 3), " b", round(b2, 3))
grid = np.random.default_rng(1).uniform(-3, 3, (20000, 2))
print(f"share of the plane where they disagree {np.mean(np.sign(grid @ w + b) != np.sign(grid @ w2 + b2)):.4f}")
rest = ~keep
alpha3, b3, _ = smo(X[rest] @ X[rest].T, y[rest], C=1.0)
without = 2 / np.linalg.norm(weights(alpha3, y[rest], X[rest]))
print(f"margin without them {without:.3f}, with them {2 / np.linalg.norm(w):.3f}")
