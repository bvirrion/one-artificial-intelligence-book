"""Exercise 6: a proposer that never changes the seed. Does the loop still overfit?"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import recipes  # noqa: E402
from recipes import BASE, accuracy, research, trial  # noqa: E402

edit = recipes.edit


def no_seed(recipe, rng):
    """Draw edits until one is not a change of seed."""
    while True:
        knob, new = edit(recipe, rng)
        if knob != "seed":
            return knob, new


def validation(recipe):
    return accuracy(trial(recipe)["val"])


for name, proposer in (("with seed edits", edit), ("without", no_seed)):
    recipes.edit = proposer
    rows = []
    for s in range(5):
        best = research(validation, seed=s)[-1]["best"]
        rows.append([100 * (validation(best) - validation(BASE)),
                     100 * (accuracy(trial(best)["test"]) - accuracy(trial(BASE)["test"])),
                     best["seed"] != BASE["seed"]])
    claimed, fresh, moved = np.mean(rows, axis=0)
    print(f"{name:<16} claimed +{claimed:.2f}, fresh +{fresh:.2f}, "
          f"seed changed in {moved:.0%} of loops")
