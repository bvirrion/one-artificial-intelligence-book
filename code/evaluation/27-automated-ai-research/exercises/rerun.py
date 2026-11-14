"""Exercise 7: rerun each loop's final recipe and the start with five new seeds, and score
both on the same validation images: how much of the claimed gain survives a rerun?"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from recipes import BASE, accuracy, research, trial  # noqa: E402

SEEDS = range(1001, 1006)


def validation(recipe):
    return accuracy(trial(recipe)["val"])


def rerun(recipe, part):
    return np.mean([accuracy(trial(recipe | {"seed": s})[part]) for s in SEEDS])


rows = []
for s in range(5):
    best = research(validation, seed=s)[-1]["best"]
    rows.append([100 * (validation(best) - validation(BASE)),
                 100 * (rerun(best, "val") - rerun(BASE, "val")),
                 100 * (accuracy(trial(best)["test"]) - accuracy(trial(BASE)["test"])),
                 100 * (rerun(best, "test") - rerun(BASE, "test"))])
    print("loop {}: claimed {:+.1f}, rerun on validation {:+.2f}, fresh {:+.2f}, "
          "rerun on fresh {:+.2f}".format(s, *rows[-1]))
print("mean:   claimed {:+.1f}, rerun on validation {:+.2f}, fresh {:+.2f}, "
      "rerun on fresh {:+.2f}".format(*np.mean(rows, axis=0)))
