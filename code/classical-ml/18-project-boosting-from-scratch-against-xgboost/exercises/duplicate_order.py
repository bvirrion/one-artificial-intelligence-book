"""Exercise 6: exact duplicates without column sampling; which copy gets the credit, and does order decide it?"""
import numpy as np
import xgboost as xgb
from s02_binner_fixed import table


def shares(data):
    model = xgb.XGBClassifier(n_estimators=100, max_depth=3, n_jobs=1).fit(data[:4000], y[:4000])
    contribs = model.get_booster().predict(xgb.DMatrix(data[4000:], nthread=1), pred_contribs=True)[:, :-1]
    s = np.abs(contribs).mean(0)
    return s / s.sum()


X, y = table()


def main():
    first = shares(np.c_[X, X[:, 10]])  # the copy is the last column
    second = shares(np.c_[X[:, 10], X])  # the copy is the first column
    return (round(float(first[10]), 3), round(float(first[11]), 3)), (round(float(second[0]), 3),
                                                                       round(float(second[11]), 3))


if __name__ == "__main__":
    print(main())
