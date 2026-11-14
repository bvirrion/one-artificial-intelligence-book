"""Shared by exercises 5 and 6 and the weekend problem: two committees score a paper as its
quality plus independent noise, so their scores are standard normals with correlation rho;
each accepts the papers above the same threshold."""
from scipy.optimize import brentq
from scipy.stats import multivariate_normal, norm


def both(p, rho):
    """Probability that both committees accept, at acceptance rate p."""
    t = norm.ppf(1 - p)
    return multivariate_normal(mean=[0, 0], cov=[[1, rho], [rho, 1]]).cdf([-t, -t])


def agree(p, rho):
    """Of the papers one committee accepts, the share the other accepts too."""
    return both(p, rho) / p


def fit(p, target):
    return brentq(lambda r: agree(p, r) - target, 0.0, 0.99)
