"""Exercise 7: axis-aligned boxes in three dimensions have VC dimension 6."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from s07_shatter import rectangle_can, shattered  # noqa: E402  (the bounding-box test works in any dimension)


def six():
    P = np.vstack([np.eye(3), -np.eye(3)])
    return shattered(P, rectangle_can)


def random_sevens(tries=2000, seed=0):
    rng = np.random.default_rng(seed)
    return sum(shattered(rng.random((7, 3)), rectangle_can) for _ in range(tries))


if __name__ == "__main__":
    print(six(), random_sevens())
