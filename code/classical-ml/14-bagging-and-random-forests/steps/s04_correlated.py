import numpy as np


def committee(rho, members, draws=20000, sigma=1.0, seed=0):
    """Variance of the mean of `members` predictors, each of variance sigma^2, every pair with correlation rho."""
    rng = np.random.default_rng(seed)
    shared = rng.normal(size=(draws, 1))
    own = rng.normal(size=(draws, members))
    each = sigma * (np.sqrt(rho) * shared + np.sqrt(1 - rho) * own)
    return each.mean(axis=1).var()


print(" rho  members  measured  formula")
for rho in (0.0, 0.3, 0.7):
    for members in (1, 10, 100):
        formula = rho + (1 - rho) / members
        print(f"{rho:4.1f} {members:8d} {committee(rho, members):9.4f} {formula:8.4f}")
