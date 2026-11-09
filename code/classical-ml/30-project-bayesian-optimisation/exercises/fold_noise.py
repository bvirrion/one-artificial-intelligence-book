"""Exercise 6: how much the CV score of one setting moves with the cut of the folds."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from s01_objective import settings  # noqa: E402
from s02_random import random_search  # noqa: E402
from s05_loop import bayes_opt  # noqa: E402
from s11_final import fresh_cv  # noqa: E402


def noise(cuts=20):
    out = {}
    for name, (U, v) in (("random", random_search(0)), ("Bayesian", bayes_opt(0))):
        scores = [fresh_cv(settings(U[v.argmax()]), (split,)) for split in range(1, cuts + 1)]
        out[name] = (round(float(v.max()), 4), round(float(np.mean(scores)), 4), round(float(np.std(scores)), 4))
    return out


if __name__ == "__main__":
    for name, (cv, mean, sd) in noise().items():
        print(f"seed 0, {name} winner: CV {cv}; over 20 other cuts mean {mean}, sd {sd}")
