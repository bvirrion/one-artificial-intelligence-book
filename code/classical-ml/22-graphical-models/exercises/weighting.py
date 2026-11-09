"""Exercise 5: likelihood weighting against rejection sampling on rare evidence, over 20 seeds."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from s04_sampling import P_NEIGHBOUR, P_RAIN, P_WET, prob, rejection  # noqa: E402

EVIDENCE = {"wet": 0, "sprinkler": 1, "neighbour": 1}


def weighting(n, seed):
    """Sample only the unobserved node; weight each sample by the probability of the evidence given it."""
    rng = np.random.default_rng(seed)
    r = rng.random(n) < P_RAIN
    w = np.where(r, (1 - P_WET[1, 1]) * P_NEIGHBOUR[1], (1 - P_WET[0, 1]) * P_NEIGHBOUR[0])
    return float((w * r).sum() / w.sum())


def main(n=100_000, seeds=20):
    exact = prob({"rain": 1}, EVIDENCE)
    rej = np.array([rejection({"rain": 1}, EVIDENCE, n, seed=s)[0] for s in range(seeds)])
    lw = np.array([weighting(n, s) for s in range(seeds)])
    return (round(exact, 4), round(float(np.abs(rej - exact).mean()), 4), round(float(np.abs(lw - exact).mean()), 4),
            round(float(rej.std()), 4), round(float(lw.std()), 4))


if __name__ == "__main__":
    print(main())
