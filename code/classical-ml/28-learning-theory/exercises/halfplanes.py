"""Exercise 5: half-planes in the plane. Three collinear points are not shattered; no set of four is."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from s07_shatter import halfplane_can, shattered  # noqa: E402


def collinear():
    return shattered(np.array([[0, 0], [1, 0], [2, 0.0]]), halfplane_can)


def random_fours(tries=300, seed=0):
    rng = np.random.default_rng(seed)
    return sum(shattered(rng.random((4, 2)), halfplane_can) for _ in range(tries))


if __name__ == "__main__":
    print(collinear(), random_fours())
