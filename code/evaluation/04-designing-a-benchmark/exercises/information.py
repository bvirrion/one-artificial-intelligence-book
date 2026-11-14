"""Exercise 6: the benchmark's test information at each model's ability, and the standard
error of the ability it implies."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from bench import benchmark  # noqa: E402
from irt import fit_2pl, p_pass  # noqa: E402
from population import matrix, population  # noqa: E402

models = population()
X = matrix(benchmark(seed=1), models)
theta, a, b = fit_2pl(X)
for t in (-4, -3, -2, -1, 0, 1, 2):
    p = p_pass(t, a, b)
    info = np.sum(a**2 * p * (1 - p))
    print(f"ability {t:+d}: information {info:6.1f}  standard error {1 / np.sqrt(info):.2f}")
live = (X.mean(0) > 0) & (X.mean(0) < 1)
print(f"live items: {live.sum()}, median b {np.median(b[live]):+.2f}; abilities "
      f"{theta.min():+.2f} to {theta.max():+.2f}")
