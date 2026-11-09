import numpy as np
from s05_predictive import NOISE, PRIOR_SD, TRUE_W, features, make_data, posterior, predictive

Z90 = 1.6449  # a Gaussian lies within 1.6449 standard deviations of its mean 90 percent of the time


def coverage(x_new, sets=2000, from_prior=True, assumed_noise=NOISE, weights=True, n=5):
    """Share of fresh y at each x that fall inside the 90 percent predictive interval, over many datasets."""
    rng = np.random.default_rng(7)
    hits = np.zeros(len(x_new))
    for s in range(sets):
        w = rng.normal(0, PRIOR_SD, 2) if from_prior else TRUE_W  # the truth, drawn anew or held fixed
        x, y = make_data(n, seed=1000 + s, w=w)
        mean, cov = posterior(features(x), y, noise=assumed_noise)
        mu, var, epi = predictive(x_new, mean, cov, noise=assumed_noise)
        sd = np.sqrt(var if weights else var - epi)
        fresh = features(x_new) @ w + rng.normal(0, NOISE, len(x_new))
        hits += np.abs(fresh - mu) <= Z90 * sd
    return hits / sets


if __name__ == "__main__":
    at = np.array([2.0, 10.0])
    for name, from_prior in (("truth drawn from the prior", True), ("truth fixed at (1, 0.2)", False)):
        near, far = coverage(at, from_prior=from_prior)
        print(f"{name:27s}: 90% intervals hold at x = 2 for {near:.3f}, at x = 10 for {far:.3f}")
