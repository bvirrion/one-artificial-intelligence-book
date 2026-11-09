import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))

import numpy as np  # noqa: E402
from s06_least_squares import least_squares  # noqa: E402
from s09_correlated import correlated  # noqa: E402

x, y = correlated(noise=1.0)
loss, grad, hessian = least_squares(x, y)
mu, big = np.linalg.eigvalsh(hessian)[[0, -1]]
w_best = np.linalg.lstsq(x, y, rcond=None)[0]
w, previous = np.zeros(2), np.inf
while previous - loss(w) >= 1e-6:
    previous = loss(w)
    w = w - grad(w) / big
g = np.linalg.norm(grad(w))
print(f"mu = {mu:.5f}   gradient norm at the stop {g:.5f}")
print(f"bound |w - w*| <= |g| / mu = {g / mu:.4f}   actual {np.linalg.norm(w - w_best):.4f}")
for tol in (1e-2, 1e-3, 1e-4):
    v, t = np.zeros(2), 0
    while np.linalg.norm(grad(v)) / mu > tol:
        v, t = v - grad(v) / big, t + 1
    print(f"stop when |g| / mu < {tol:g}: {t} steps, actual distance {np.linalg.norm(v - w_best):.2e}")
