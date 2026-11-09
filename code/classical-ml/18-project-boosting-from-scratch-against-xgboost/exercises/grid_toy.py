"""Exercise 3: four knobs, only one of which matters. Grid of 2 x 2 x 2 x 2 against 16 random draws."""
import itertools

import numpy as np


def score(knobs):
    return -((knobs[0] - 0.37) ** 2)  # only the first knob matters; its best value is 0.37


def main(trials=10000, seed=0):
    rng = np.random.default_rng(seed)
    grid = max(score(k) for k in itertools.product([0.25, 0.75], repeat=4))
    random_best = np.array([max(score(k) for k in rng.random((16, 4))) for _ in range(trials)])
    return float(grid), float(np.mean(random_best > grid)), float(np.median(random_best))


if __name__ == "__main__":
    print(main())
