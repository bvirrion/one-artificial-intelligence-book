import lightgbm as lgb
import numpy as np
from sklearn.datasets import make_classification
from sklearn.metrics import roc_auc_score


def table(seed=0):
    """Generated: five noisy columns and an ID with no information, about two rows per ID, as planted."""
    X, y = make_classification(n_samples=6000, n_features=5, n_informative=3, flip_y=0.2, random_state=seed)
    ids = np.random.default_rng(seed).integers(0, 1500, 6000)
    return X[:3000], X[3000:], y[:3000], y[3000:], ids[:3000], ids[3000:]


def greedy_ts(ids_a, ya, ids, a=1.0):
    """Mean label per ID over the training rows, smoothed towards the prior with weight a."""
    p = ya.mean()
    sums = np.bincount(ids_a, ya, 1500)
    counts = np.bincount(ids_a, minlength=1500)
    return (sums[ids] + a * p) / (counts[ids] + a)


def auc_pair(Xa, ya, Xb, yb):
    model = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, n_jobs=1, verbose=-1).fit(Xa, ya)
    return roc_auc_score(ya, model.predict_proba(Xa)[:, 1]), roc_auc_score(yb, model.predict_proba(Xb)[:, 1])


if __name__ == "__main__":
    Xa, Xb, ya, yb, ida, idb = table()
    print("columns                      train AUC  test AUC")
    print("five real columns       {:10.3f} {:9.3f}".format(*auc_pair(Xa, ya, Xb, yb)))
    A = np.c_[Xa, greedy_ts(ida, ya, ida)]
    B = np.c_[Xb, greedy_ts(ida, ya, idb)]
    print("plus the ID's mean label {:9.3f} {:9.3f}".format(*auc_pair(A, ya, B, yb)))
