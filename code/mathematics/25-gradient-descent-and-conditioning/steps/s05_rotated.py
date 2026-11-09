"""A rotated bowl in five dimensions: the measured shrink per step against (k - 1) / (k + 1)."""
import numpy as np
from s01_update import descend

rng = np.random.default_rng(5)
for k in (10, 100, 1000):
    q, _ = np.linalg.qr(rng.normal(size=(5, 5)))
    curvatures = np.linspace(1, k, 5)
    hessian = q @ np.diag(curvatures) @ q.T
    path = descend(lambda v, h=hessian: h @ v, rng.normal(size=5), 2 / (1 + k), 300)
    sizes = np.linalg.norm(path, axis=1)
    print(f"k = {k:>4}: shrink per step over steps 200-300: {(sizes[300] / sizes[200]) ** 0.01:.6f}   "
          f"(k - 1) / (k + 1) = {(k - 1) / (k + 1):.6f}")
