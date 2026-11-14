"""Exercise 7: the error of 100-item estimates of the full score when the items are learnt
from 5, 8 or 11 other models."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from bench import benchmark  # noqa: E402
from irt import fit_2pl, fit_theta, p_pass  # noqa: E402
from population import matrix, population  # noqa: E402

X = matrix(benchmark(seed=1), population())
rng = np.random.default_rng(1)
for k in (5, 8, 11):
    err_mean, err_irt = [], []
    for m in range(len(X)):
        others = rng.choice(np.delete(np.arange(len(X)), m), k, replace=False)
        theta, a, b = fit_2pl(X[others], steps=800)
        for _ in range(4):
            s = rng.choice(400, 100, replace=False)
            err_mean.append(abs(X[m, s].mean() - X[m].mean()))
            t = fit_theta(X[m, s], a[s], b[s])
            err_irt.append(abs(p_pass(t, a, b).mean() - X[m].mean()))
    print(f"items learnt from {k:2} models: sample mean {np.mean(err_mean):.4f}  "
          f"IRT estimate {np.mean(err_irt):.4f}")
