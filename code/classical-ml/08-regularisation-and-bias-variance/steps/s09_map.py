import numpy as np
from s01_explode import powers, sample
from s02_ridge import ridge
from scipy.optimize import minimize

rng = np.random.default_rng(0)
x, y = sample(20, rng)
X = powers(x, 4)
Xc, yc = X - X.mean(axis=0), y - y.mean()
sigma, tau = 0.25, 2.0


def negative_log_posterior(w):
    return np.sum((yc - Xc @ w) ** 2) / (2 * sigma**2) + np.sum(w**2) / (2 * tau**2)


found = minimize(negative_log_posterior, np.zeros(4), method="BFGS", options={"gtol": 1e-9}).x
closed = ridge(X, y, sigma**2 / tau**2)[0]
print("the posterior's peak", np.round(found, 5))
print("ridge at sigma^2/tau^2", np.round(closed, 5))
print(f"strength {sigma**2 / tau**2:.5f}; largest gap {np.abs(found - closed).max():.2e}")
