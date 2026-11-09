"""Exercise 8: noise unknown. Plug in its estimate, or integrate it out: coverage of 90 percent intervals at x = 2."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from s05_predictive import NOISE, TRUE_W, features, make_data  # noqa: E402
from scipy.stats import t as student  # noqa: E402


def main(sets=4000, n=5, at=2.0):
    """Flat prior on the weights and on log noise: the predictive is Student-t with n - 2 degrees of freedom."""
    phi, rng = features(np.array([at]))[0], np.random.default_rng(11)
    plug = tee = 0
    for s in range(sets):
        x, y = make_data(n, seed=5000 + s)
        Phi = features(x)
        V = np.linalg.inv(Phi.T @ Phi)
        w = V @ Phi.T @ y
        sigma = np.sqrt(np.sum((y - Phi @ w) ** 2) / (n - 2))  # the usual estimate of the noise
        scale = sigma * np.sqrt(1 + phi @ V @ phi)
        miss = abs(phi @ TRUE_W + rng.normal(0, NOISE) - phi @ w)
        plug += miss <= 1.6449 * scale
        tee += miss <= student.ppf(0.95, n - 2) * scale
    return round(float(plug) / sets, 3), round(float(tee) / sets, 3), round(float(student.ppf(0.95, n - 2)), 3)


if __name__ == "__main__":
    print(main())
