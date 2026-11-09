import time

import numpy as np
import xgboost as xgb
from s02_binner_fixed import Binner, table
from s05_booster import boost, predict_margin
from sklearn.metrics import roc_auc_score

SETTINGS = {"rounds": 100, "eta": 0.3, "max_depth": 3, "lam": 1.0}


def ours(Xa, ya, Xb, **settings):
    binner = Binner().fit(Xa)
    start = time.perf_counter()
    trees, _ = boost(binner.transform(Xa), ya, **settings)
    seconds = time.perf_counter() - start
    return predict_margin(trees, binner.transform(Xb), settings["eta"]), seconds


def library(Xa, ya, Xb, rounds, eta, max_depth, lam):
    params = {"objective": "binary:logistic", "tree_method": "hist", "max_bin": 256, "eta": eta,
              "max_depth": max_depth, "lambda": lam, "base_score": 0.5, "nthread": 1}
    start = time.perf_counter()
    booster = xgb.train(params, xgb.DMatrix(Xa, label=ya, nthread=1), rounds)
    seconds = time.perf_counter() - start
    return booster.predict(xgb.DMatrix(Xb, nthread=1), output_margin=True), seconds


def acceptance(y, margin_ours, margin_library, tolerance=0.005):
    gap = roc_auc_score(y, margin_library) - roc_auc_score(y, margin_ours)
    return gap, float(np.corrcoef(margin_ours, margin_library)[0, 1]), abs(gap) <= tolerance


if __name__ == "__main__":
    X, y = table()
    Xa, Xb, ya, yb = X[:4000], X[4000:], y[:4000], y[4000:]
    m_ours, s_ours = ours(Xa, ya, Xb, **SETTINGS)
    m_lib, s_lib = library(Xa, ya, Xb, **SETTINGS)
    gap, corr, passed = acceptance(yb, m_ours, m_lib)
    print(f"test AUC: ours {roc_auc_score(yb, m_ours):.4f}, XGBoost {roc_auc_score(yb, m_lib):.4f}")
    print(f"gap {gap:+.4f}, correlation of margins {corr:.4f}, acceptance: {'passed' if passed else 'FAILED'}")
    print(f"seconds: ours {s_ours:.2f}, XGBoost {s_lib:.2f}, ratio {s_ours / s_lib:.0f}")
