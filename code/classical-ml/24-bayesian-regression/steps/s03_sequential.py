import numpy as np
from s02_posterior import NOISE, PRIOR_SD, features, make_data, posterior


def update(mean, cov, phi, y, noise=NOISE):
    """One point at a time: yesterday's posterior is today's prior."""
    precision = np.linalg.inv(cov) + np.outer(phi, phi) / noise**2
    new_cov = np.linalg.inv(precision)
    return new_cov @ (np.linalg.inv(cov) @ mean + phi * y / noise**2), new_cov


if __name__ == "__main__":
    x, y = make_data()
    mean, cov = np.zeros(2), PRIOR_SD**2 * np.eye(2)
    for phi, target in zip(features(x), y, strict=True):
        mean, cov = update(mean, cov, phi, target)
        print(f"after x = {phi[1]:.2f}: mean {np.round(mean, 3)}, slope sd {np.sqrt(cov[1, 1]):.3f}")
    batch_mean, batch_cov = posterior(features(x), y)
    print(f"largest difference from all at once: mean {np.abs(mean - batch_mean).max():.1e},"
          f" covariance {np.abs(cov - batch_cov).max():.1e}")
