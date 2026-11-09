import numpy as np
from s05_predictive import NOISE, PRIOR_SD, features, make_data, posterior
from sklearn.linear_model import Ridge

if __name__ == "__main__":
    x, y = make_data()
    mean, _ = posterior(features(x), y)
    lam = NOISE**2 / PRIOR_SD**2  # the ridge penalty that this prior and this noise imply
    ridge = Ridge(alpha=lam, fit_intercept=False).fit(features(x), y)  # the prior shrinks the intercept too
    print(f"posterior mean (the MAP) {np.round(mean, 6)}")
    print(f"ridge, lambda = {lam:.2f}   {np.round(ridge.coef_, 6)}")
    print(f"largest difference {np.abs(mean - ridge.coef_).max():.1e}")
