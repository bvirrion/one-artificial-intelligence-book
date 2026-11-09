"""Weekend problem: how far a line can be trusted. Epistemic variance against x, by formula and by simulation."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from s05_predictive import NOISE, TRUE_W, features, make_data, posterior, predictive  # noqa: E402


def main(sims=20000):
    x, _ = make_data()
    n, xbar, sxx = len(x), float(x.mean()), float(((x - x.mean()) ** 2).sum())
    cross_flat = xbar + np.sqrt(sxx * (1 - 1 / n))  # where sigma^2 (1/n + (x - xbar)^2 / Sxx) = sigma^2
    grid = np.linspace(0, 20, 2001)
    rng = np.random.default_rng(9)
    _, y0 = make_data()
    mean, cov = posterior(features(x), y0)
    epi = predictive(grid, mean, cov)[2]
    cross_prior = float(grid[np.argmax(epi >= NOISE**2)])
    Y = features(x) @ TRUE_W + rng.normal(0, NOISE, (sims, n))  # same x, fresh noise
    W = np.linalg.lstsq(features(x), Y.T, rcond=None)[0]  # least squares on each simulated dataset
    spread = np.var(features(grid) @ W, axis=1)  # the fitted line's variance at each x
    cross_sim = float(grid[np.argmax(spread >= NOISE**2)])
    quad = np.polyfit(grid, epi, 2)
    return (round(xbar, 3), round(sxx, 3), round(float(cross_flat), 2), round(cross_prior, 2), round(cross_sim, 2),
            tuple(np.round(quad, 4).tolist()), round(float(cov[1, 1]), 4))


if __name__ == "__main__":
    print(main())
