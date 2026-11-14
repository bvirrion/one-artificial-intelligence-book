"""Exercise 4: the share of items no model or every model passes, as the knobs get harder,
and each model's score on the live items alone."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from bench import benchmark  # noqa: E402
from population import matrix, population  # noqa: E402

models = population()
for hard in (0.0, 0.3, 0.6):
    X = matrix(benchmark(seed=11, hard=hard, name=f"dead{hard}"), models)
    p = X.mean(axis=0)
    live = (p > 0) & (p < 1)
    print(f"knobs on with probability {hard}: none {np.sum(p == 0)}, all {np.sum(p == 1)}, "
          f"live {live.sum()}; scores {X.mean(1).min():.3f} to {X.mean(1).max():.3f}, "
          f"on live items {X[:, live].mean(1).min():.3f} to {X[:, live].mean(1).max():.3f}")
