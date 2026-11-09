import numpy as np
import xgboost as xgb
from sklearn.datasets import make_classification
from sklearn.metrics import roc_auc_score


def table():
    """Generated: a noisy table, where many rows sit near the boundary. Two halves of 2 000 rows."""
    X, y = make_classification(n_samples=4000, n_features=10, n_informative=4, flip_y=0.15, random_state=0)
    return X[:2000], X[2000:], y[:2000], y[2000:]


if __name__ == "__main__":
    Xa, Xb, ya, yb = table()
    params = {"objective": "binary:logistic", "max_depth": 3, "eta": 0.1, "nthread": 1}
    booster = xgb.train(params, xgb.DMatrix(Xa, label=ya, nthread=1), num_boost_round=100)
    scores = booster.predict(xgb.DMatrix(Xb, nthread=1), output_margin=True)  # a flag copied from another script
    p = booster.predict(xgb.DMatrix(Xb, nthread=1))
    print(f"accuracy at 0.5: {np.mean((scores > 0.5) == yb):.3f}, AUC {roc_auc_score(yb, scores):.3f}")
    print(f"with probabilities, accuracy at 0.5: {np.mean((p > 0.5) == yb):.3f}, AUC {roc_auc_score(yb, p):.3f}")
    print(f"decisions that differ: {np.sum((scores > 0.5) != (p > 0.5))} of {len(yb)}")
    print(f"the scores run from {scores.min():.2f} to {scores.max():.2f};"
          f" outside [0, 1]: {np.mean((scores < 0) | (scores > 1)):.0%}")
    print(f"a score of 0.5 is a probability of {1 / (1 + np.exp(-0.5)):.3f}")
