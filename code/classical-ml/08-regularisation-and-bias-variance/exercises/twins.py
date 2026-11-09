"""Exercise 6: ridge splits an exact twin evenly; lasso has no preference."""
import common  # noqa: F401
import numpy as np
from s02_ridge import ridge
from s06_coordinate import lasso


def main():
    rng = np.random.default_rng(4)
    a = rng.normal(size=100)
    y = 3 * a + rng.normal(0, 0.5, 100)
    single = ridge(a[:, None], y, 1.0)[0][0]
    w = ridge(np.column_stack([a, a]), y, 1.0)[0]
    half = ridge(a[:, None], y, 0.5)[0][0]
    v = lasso(np.column_stack([a, a]), y, 0.1)[0]
    return float(single), w, float(half), v


if __name__ == "__main__":
    print(main())
