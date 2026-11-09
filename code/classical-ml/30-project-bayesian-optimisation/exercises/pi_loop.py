"""Exercise 4: probability of improvement as the acquisition function, against expected improvement."""
import sys
from pathlib import Path

import numpy as np
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from s05_loop import bayes_opt  # noqa: E402
from s09_noise_floor import Surrogate  # noqa: E402
from s10_mean_only import spread  # noqa: E402


def probability_of_improvement(mean, sd, best):
    return norm.cdf((mean - best) / sd)


def compare(seeds=10):
    out = {}
    for name, kw in (("EI", {}), ("PI", {"acquisition": probability_of_improvement})):
        runs = [bayes_opt(seed, surrogate=Surrogate, **kw) for seed in range(seeds)]
        best = np.array([np.maximum.accumulate(v) for _, v in runs])
        out[name] = tuple(round(float(best[:, m - 1].mean()), 4) for m in (10, 25, 40)) + (
            round(float(np.median([spread(U) for U, _ in runs])), 3),)
    return out


if __name__ == "__main__":
    for name, row in compare().items():
        print(f"{name}: mean best at 10, 25, 40 tries {row[:3]}; distance to the nearest earlier try {row[3]}")
