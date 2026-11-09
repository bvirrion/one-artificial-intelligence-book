"""Exercise 7: the MAP of a Gaussian prior with any basis equals ridge with lambda = noise^2 / prior_sd^2."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from s05_predictive import posterior  # noqa: E402
from sklearn.linear_model import Ridge  # noqa: E402


def main(trials=200):
    rng, worst = np.random.default_rng(5), 0.0
    for _ in range(trials):
        n, d = rng.integers(3, 40), rng.integers(1, 8)
        Phi, y = rng.normal(size=(n, d)), rng.normal(size=n)
        noise, prior_sd = rng.uniform(0.1, 3), rng.uniform(0.1, 3)
        mean, _ = posterior(Phi, y, noise=noise, prior_sd=prior_sd)
        ridge = Ridge(alpha=noise**2 / prior_sd**2, fit_intercept=False).fit(Phi, y).coef_
        worst = max(worst, float(np.abs(mean - ridge).max() / (np.abs(mean).max() + 1e-12)))
    return trials, worst < 1e-8


if __name__ == "__main__":
    print(main())
