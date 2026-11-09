"""A line under Gaussian noise: maximum likelihood against least squares."""
import numpy as np
from scipy.optimize import minimize

rng = np.random.default_rng(7)
x = np.linspace(0, 10, 30)
y = 2.0 + 0.5 * x + rng.normal(0.0, 0.3, size=x.size)


def negative_log_likelihood(theta):
    a, b, log_sigma = theta
    r = y - (a + b * x)
    return np.sum(0.5 * (r / np.exp(log_sigma)) ** 2 + log_sigma)


ml = minimize(negative_log_likelihood, x0=[0.0, 0.0, 0.0]).x
A = np.column_stack([np.ones_like(x), x])
ls, rss = np.linalg.lstsq(A, y, rcond=None)[:2]
print(f"maximum likelihood: a = {ml[0]:.5f}   b = {ml[1]:.5f}   sigma = {np.exp(ml[2]):.5f}")
print(f"least squares:      a = {ls[0]:.5f}   b = {ls[1]:.5f}   sqrt(RSS / n) = {np.sqrt(rss[0] / x.size):.5f}")
