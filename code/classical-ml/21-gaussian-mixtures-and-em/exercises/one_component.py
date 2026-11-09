"""Exercise 3: EM with one component stops after one step at the sample mean and deviation."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from s04_loop import em, sample  # noqa: E402


def main():
    x, _ = sample()
    one = {"w": np.array([1.0]), "mu": np.array([5.0]), "sd": np.array([0.3])}
    params, history = em(x, one)
    return (len(history) - 1, round(float(params["mu"][0]), 4), round(float(params["sd"][0]), 4),
            round(float(x.mean()), 4), round(float(x.std()), 4))


if __name__ == "__main__":
    print(main())
