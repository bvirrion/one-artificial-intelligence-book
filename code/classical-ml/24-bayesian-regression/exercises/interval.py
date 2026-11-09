"""Exercise 3: the 90 percent predictive interval at x = 10, and the chance that y there is below zero."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from s05_predictive import features, make_data, posterior, predictive  # noqa: E402
from scipy.stats import norm  # noqa: E402


def main():
    x, y = make_data()
    mean, cov = posterior(features(x), y)
    mu, var, _ = predictive(10.0, mean, cov)
    sd = float(np.sqrt(var[0]))
    m = float(mu[0])
    below = float(norm.cdf(0, m, sd))
    return round(m, 3), round(sd, 3), round(m - 1.6449 * sd, 2), round(m + 1.6449 * sd, 2), round(below, 3)


if __name__ == "__main__":
    print(main())
