"""Exercise 8: models X and Y graded by the own judge (trained on X's phrasing), corrected
with an audit of 200 of X's replies, then with an audit of each model's own replies."""
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from describe import replies  # noqa: E402
from judges import judge  # noqa: E402

score = judge("own")
runs = {"X": replies(1000, seed=31, phrasings="x"), "Y": replies(1000, seed=32, phrasings="y")}
graded = {k: (np.array(score([w for w, *_ in t], [r for _, r, _ in t])) > 0.5,
              np.array([g == 3 for *_, g in t])) for k, t in runs.items()}


def rates(j, truth):
    return j[truth].mean(), (~j[~truth]).mean()


def corrected(raw, sens, spec):
    return (raw + spec - 1) / (sens + spec - 1)


audit = random.Random(0).sample(range(1000), 200)
x_rates = rates(*(a[audit] for a in graded["X"]))
for k, (j, truth) in graded.items():
    own = rates(j[audit], truth[audit])
    print(f"{k}  truth {truth.mean():.3f}  judge {j.mean():.3f}  corrected with X's audit "
          f"{corrected(j.mean(), *x_rates):.3f}  with its own {corrected(j.mean(), *own):.3f}"
          f"  (passes right {own[0]:.2f}, fails wrong {own[1]:.2f})")
