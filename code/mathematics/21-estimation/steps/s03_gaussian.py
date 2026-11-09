"""A Gaussian's mean and variance: the formulas against a numerical maximum."""
import numpy as np
from scipy.optimize import minimize

rng = np.random.default_rng(0)
x = rng.normal(3.0, 2.0, size=200)


def negative_log_likelihood(theta):
    mu, log_sigma = theta
    sigma = np.exp(log_sigma)
    return np.sum(0.5 * ((x - mu) / sigma) ** 2 + log_sigma + 0.5 * np.log(2 * np.pi))


result = minimize(negative_log_likelihood, x0=[0.0, 0.0])
mu, sigma = result.x[0], np.exp(result.x[1])
print(f"by formula:   mean {x.mean():.5f}   variance {np.mean((x - x.mean()) ** 2):.5f}")
print(f"by minimize:  mean {mu:.5f}   variance {sigma ** 2:.5f}")
print(f"np.var(x) = {np.var(x):.5f}")
