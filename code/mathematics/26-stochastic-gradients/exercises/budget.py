import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))

import numpy as np  # noqa: E402
from s01_full import best_loss, gradient, loss, make_data  # noqa: E402

x, y = make_data()
n, best = len(y), best_loss(x, y)
sigma2, spread = best, np.trace(x.T @ x) / n
curvatures = np.linalg.eigvalsh(2 * x.T @ x / n)
mu, top = curvatures[0], curvatures[-1]
start = loss(x, y, np.zeros(x.shape[1])) - best
print(f"sigma^2 = {sigma2:.4f}, tr = {spread:.3f}, mu = {mu:.4f}, L = {top:.4f}, k = {top / mu:.2f}, E0 = {start:.3f}")
for target in (1e-2, 1e-3, 1e-4, 1e-5):
    w, passes = np.zeros(x.shape[1]), 0
    while loss(x, y, w) - best > target:
        w, passes = w - 2 / (mu + top) * gradient(x, y, w), passes + 1
    full_formula = n * top / mu / 4 * np.log(start / target)
    rate = target * 32 / (2 * sigma2 * spread)
    rng, w, steps = np.random.default_rng(1), np.zeros(x.shape[1]), 0
    while steps % (10 if steps < 1_000 else 100) or loss(x, y, w) - best > target:
        i = rng.integers(0, n, 32)
        w, steps = w - rate * 2 * x[i].T @ (x[i] @ w - y[i]) / 32, steps + 1
    sgd_formula = sigma2 * spread * np.log(2 * start / target) / (mu * target)
    print(f"target {target:.0e}: full {passes:>2} passes, {passes * n:.2e} example gradients "
          f"(bound {full_formula:.2e}); "
          f"SGD at rate {rate:.0e}: {32 * steps:.2e} (bound {sgd_formula:.2e})")
