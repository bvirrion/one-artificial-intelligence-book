import numpy as np
from s04_hinge import clouds, hinge_fit
from s05_smo_core import smo, weights

X, y = clouds()
alpha, b, sweeps = smo(X @ X.T, y, C=1.0)
w = weights(alpha, y, X)
print("sweeps", sweeps, " support vectors", int((alpha > 1e-6).sum()))
print("SMO         w", np.round(w, 3), " b", round(b, 3), f" margin {2 / np.linalg.norm(w):.3f}")
w0, b0 = hinge_fit(X, y)
print("subgradient w", np.round(w0, 3), " b", round(b0, 3), f" margin {2 / np.linalg.norm(w0):.3f}")
print(f"sum of alpha * y {np.sum(alpha * y):.1e}")
print(f"smallest y(w.x + b) {np.min(y * (X @ w + b)):.3f}")
