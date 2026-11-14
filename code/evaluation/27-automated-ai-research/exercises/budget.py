"""Exercise 8: random search with 10 to 300 runs, the mean of five searches: the claimed and
the fresh gain of the best run, the start included."""
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from recipes import BASE, accuracy, sample, trial  # noqa: E402


def gains(recipe):
    return [100 * (accuracy(trial(recipe)[p]) - accuracy(trial(BASE)[p]))
            for p in ("val", "test")]


searches = []
for s in range(5):
    rng = random.Random(100 + s)
    searches.append([sample(rng) for _ in range(300)])
print("runs  claimed  fresh  gap")
for n in (10, 30, 100, 300):
    best = [max([BASE, *found[:n]], key=lambda r: accuracy(trial(r)["val"]))
            for found in searches]  # the tuned start is always one of the candidates
    claimed, fresh = np.mean([gains(b) for b in best], axis=0)
    print(f"{n:>4}  {claimed:+6.2f} {fresh:+6.2f}  {claimed - fresh:4.2f}")
