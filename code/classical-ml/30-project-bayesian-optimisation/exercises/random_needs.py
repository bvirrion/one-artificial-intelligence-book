"""Exercise 5: how many random tries reach a target, from the 400 random tries' scores."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from s02_random import random_search  # noqa: E402

TARGETS = (0.9149, 0.9161)  # Bayesian optimisation's mean best at 25 and at 40 tries


def needs():
    v = np.concatenate([random_search(seed)[1] for seed in range(10)])
    out = {}
    for t in TARGETS:
        p = np.mean(v >= t)  # chance one random try reaches t
        out[t] = (int(np.sum(v >= t)), round(float(p), 4), int(np.ceil(np.log(0.5) / np.log(1 - p))))
    return out


if __name__ == "__main__":
    for t, (k, p, n) in needs().items():
        print(f"target {t}: {k} of 400 tries reach it, p = {p}; tries for an even chance: {n}")
