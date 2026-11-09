"""Exercise 2: the posterior mean and the predictive sd at x = 10 as the prior widens."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from s05_predictive import features, make_data, posterior, predictive  # noqa: E402


def main():
    x, y = make_data()
    out = {}
    for sd in (0.1, 1.0, 10.0, 100.0):
        mean, cov = posterior(features(x), y, prior_sd=sd)
        out[sd] = (tuple(np.round(mean, 3).tolist()), round(float(np.sqrt(predictive(10.0, mean, cov)[1][0])), 2))
    out["least squares"] = tuple(np.round(np.linalg.lstsq(features(x), y, rcond=None)[0], 3).tolist())
    return out


if __name__ == "__main__":
    print(main())
