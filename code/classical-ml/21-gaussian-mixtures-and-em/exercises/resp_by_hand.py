"""Exercise 1: the responsibilities of x = 0.3 under the true parameters of s01, by hand."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from s04_loop import TRUE, densities, e_step  # noqa: E402


def main():
    x = np.array([0.3])
    d = densities(x, **TRUE)[0]
    return [round(float(v), 4) for v in d], [round(float(v), 4) for v in e_step(x, **TRUE)[0]]


if __name__ == "__main__":
    print(main())
