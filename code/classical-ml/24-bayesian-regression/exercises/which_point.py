"""Exercise 6: which of the five points shrinks the slope's uncertainty most, and does the order matter?"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from s03_sequential import update  # noqa: E402
from s05_predictive import PRIOR_SD, features, make_data  # noqa: E402


def main():
    x, y = make_data()
    Phi = features(x)
    alone = [round(float(np.sqrt(update(np.zeros(2), PRIOR_SD**2 * np.eye(2), p, t)[1][1, 1])), 3)
             for p, t in zip(Phi, y, strict=True)]
    results = []
    for order in (range(5), reversed(range(5))):
        mean, cov = np.zeros(2), PRIOR_SD**2 * np.eye(2)
        for i in order:
            mean, cov = update(mean, cov, Phi[i], y[i])
        results.append(mean)
    return tuple(np.round(x, 2).tolist()), tuple(alone), float(np.abs(results[0] - results[1]).max()) < 1e-12


if __name__ == "__main__":
    print(main())
