"""Exercise 1: the maximum likelihood rate of an exponential, by formula and by search."""
import numpy as np
from scipy.optimize import minimize_scalar

rng = np.random.default_rng(21)
x = rng.exponential(1 / 2.5, size=400)


def negative_log_likelihood(rate):
    return -(x.size * np.log(rate) - rate * x.sum())


found = minimize_scalar(negative_log_likelihood, bounds=(0.01, 20), method="bounded").x
print(f"1 / mean = {1 / x.mean():.5f}   by search: {found:.5f}")
