"""Exercise 5: the loop scored on the first n validation images, for three sizes."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from recipes import BASE, accuracy, research, trial  # noqa: E402

print("images  claimed  fresh  survives")
for n in (50, 100, 200):
    rows = []
    for s in range(5):
        def score(recipe, n=n):
            return accuracy(trial(recipe)["val"], slice(0, n))
        best = research(score, seed=s)[-1]["best"]
        rows.append([100 * (score(best) - score(BASE)),
                     100 * (accuracy(trial(best)["test"]) - accuracy(trial(BASE)["test"]))])
    claimed, fresh = np.mean(rows, axis=0)
    print(f"{n:>6}  {claimed:+6.2f} {fresh:+6.2f}  {fresh / claimed:7.0%}")
