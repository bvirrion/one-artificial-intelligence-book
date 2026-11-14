import random

import numpy as np
from recipes import BASE, accuracy, research, sample, trial


def validation(recipe):
    """The loop's score: accuracy on the 200 validation images."""
    return accuracy(trial(recipe)["val"])


def gains(best):
    return [100 * (accuracy(trial(best)[p]) - accuracy(trial(BASE)[p]))
            for p in ("val", "test")]


loop, rand = [], []
for s in range(5):
    loop.append(gains(research(validation, tries=300, seed=s)[-1]["best"]))
    rng = random.Random(100 + s)
    recipes = [sample(rng) for _ in range(300)]  # equal budget: 300 runs
    rand.append(gains(max(recipes, key=validation)))
for name, rows in (("the loop", loop), ("random search", rand)):
    claimed, fresh = np.mean(rows, axis=0)
    print(f"{name:<14} validation +{claimed:.2f}, fresh test +{fresh:.2f} "
          f"({fresh / claimed:.0%} survives), 300 runs each")
