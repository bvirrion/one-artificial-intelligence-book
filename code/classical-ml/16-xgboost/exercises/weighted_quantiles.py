"""Exercise 5: candidate cuts placed by quantiles weighted with h crowd into the rows the model is unsure of."""
import numpy as np
import xgboost as xgb
from sklearn.datasets import load_breast_cancer


def weighted_cuts(values, weights, pieces):
    order = np.argsort(values)
    share = np.cumsum(weights[order]) / weights.sum()
    return [float(values[order][np.searchsorted(share, q)]) for q in np.arange(1, pieces) / pieces]


def main():
    X, y = load_breast_cancer(return_X_y=True)
    params = {"objective": "binary:logistic", "max_depth": 2, "eta": 0.3, "nthread": 1}
    booster = xgb.train(params, xgb.DMatrix(X, label=y, nthread=1), 20)
    p = booster.predict(xgb.DMatrix(X, nthread=1))
    h = p * (1 - p)
    x = X[:, 22]  # the worst perimeter
    plain = weighted_cuts(x, np.ones(len(x)), 5)
    weighted = weighted_cuts(x, h, 5)
    unsure = (h > 0.1)
    return plain, weighted, float(np.median(x[unsure])), int(unsure.sum()), float(h.sum())


if __name__ == "__main__":
    print(main())
