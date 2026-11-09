import numpy as np
import xgboost as xgb
from sklearn.metrics import log_loss


def table(n, seed):
    """Generated: two weak columns; the first is erased far more often when the label is 1, as planted."""
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    X = rng.normal(size=(n, 2)) + 0.5 * y[:, None]
    X[rng.random(n) < np.where(y == 1, 0.5, 0.05), 0] = np.nan
    return X, y


def fit_score(Xa, ya, Xb, yb):
    params = {"objective": "binary:logistic", "max_depth": 3, "eta": 0.1, "nthread": 1}
    booster = xgb.train(params, xgb.DMatrix(Xa, label=ya, nthread=1), num_boost_round=100)
    return log_loss(yb, booster.predict(xgb.DMatrix(Xb, nthread=1)))


if __name__ == "__main__":
    Xa, ya = table(3000, 0)
    Xb, yb = table(3000, 1)
    mean = np.nanmean(Xa[:, 0])
    print(f"missing: {np.isnan(Xa[:, 0]).mean():.0%} of rows; label 1 among them: {ya[np.isnan(Xa[:, 0])].mean():.2f}")
    for name, fill in (("left as NaN", None), ("sentinel -999", -999.0), ("mean imputed", mean)):
        A, B = (Xa, Xb) if fill is None else (np.nan_to_num(Xa, nan=fill), np.nan_to_num(Xb, nan=fill))
        print(f"{name:14s} test log-loss {fit_score(A, ya, B, yb):.4f}")
    rng = np.random.default_rng(2)
    A, B = Xa.copy(), Xb.copy()
    for M in (A, B):  # fill each hole with a random observed value: the fact of missingness is lost
        M[np.isnan(M[:, 0]), 0] = rng.choice(Xa[~np.isnan(Xa[:, 0]), 0], np.isnan(M[:, 0]).sum())
    print(f"random draws   test log-loss {fit_score(A, ya, B, yb):.4f}")
    A, B = (np.c_[np.nan_to_num(M, nan=mean), np.isnan(M[:, 0])] for M in (Xa, Xb))
    print(f"mean imputed plus a missing flag: test log-loss {fit_score(A, ya, B, yb):.4f}")
