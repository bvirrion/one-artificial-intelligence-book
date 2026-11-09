import numpy as np
from s01_rentals import make_rentals
from s03_scores import fit, split
from s06_more import design
from s10_corrupt import huber_fit
from sklearn.linear_model import HuberRegressor, LinearRegression

table = make_rentals()
X, count = design(table), table["count"]
train, _ = split(len(count))
ours = fit(X[train], count[train])
theirs = LinearRegression(fit_intercept=False).fit(X[train], count[train]).coef_
print(f"largest difference from LinearRegression {np.abs(ours - theirs).max():.2e}")
y = count[train] / 1000
library = HuberRegressor(epsilon=1.35, alpha=0.0, fit_intercept=False, max_iter=5000, tol=1e-9).fit(X[train], y)
ours = huber_fit(X[train], y, delta=1.35 * library.scale_, steps=200)
print(f"largest difference from HuberRegressor {np.abs(ours - library.coef_).max():.4f}")
