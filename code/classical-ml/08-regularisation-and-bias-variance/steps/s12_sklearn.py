import numpy as np
from s01_explode import powers, sample
from s02_ridge import ridge
from s06_coordinate import lasso
from sklearn.linear_model import Lasso, Ridge

rng = np.random.default_rng(0)
x, y = sample(40, rng)
X = powers(x)
X = X / X.std(axis=0)
ours, _ = ridge(X, y, 0.1)
theirs = Ridge(alpha=0.1).fit(X, y).coef_
print(f"ridge: largest gap {np.abs(ours - theirs).max():.2e}")
ours, _, _ = lasso(X, y, 0.02)
theirs = Lasso(alpha=0.02, tol=1e-10, max_iter=100000).fit(X, y).coef_
zeros = int(np.sum(ours == 0)), int(np.sum(theirs == 0))
print(f"lasso: largest gap {np.abs(ours - theirs).max():.2e}; zeros {zeros[0]} and {zeros[1]}")
