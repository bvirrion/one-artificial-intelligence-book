"""Weekend problem: the singleton leak. Share of rows whose category occurs once, and what it buys."""
import lightgbm as lgb
import numpy as np
from s12_ordered_ts import ordered_ts
from sklearn.datasets import make_classification
from sklearn.metrics import roc_auc_score


def greedy(ids_a, ya, ids, a=1.0):
    p = ya.mean()
    m = int(max(ids_a.max(), ids.max())) + 1
    return (np.bincount(ids_a, ya, m)[ids] + a * p) / (np.bincount(ids_a, minlength=m)[ids] + a)


def fit_auc(A, ya, B, yb):
    model = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, n_jobs=1, verbose=-1).fit(A, ya)
    return float(roc_auc_score(yb, model.predict_proba(B)[:, 1]))


def singleton_spread(n=3000, k=30000, seeds=200):
    """The singleton share over many ID columns: mean and standard deviation, against one draw."""
    shares = []
    for seed in range(seeds):
        ids = np.random.default_rng(seed).integers(0, k, n)
        shares.append(np.mean(np.bincount(ids, minlength=k)[ids] == 1))
    return float(np.mean(shares)), float(np.std(shares))


def main(n=3000, cardinalities=(30, 300, 1500, 3000, 30000)):
    X, y = make_classification(n_samples=2 * n, n_features=5, n_informative=3, flip_y=0.2, random_state=0)
    Xa, Xb, ya, yb = X[:n], X[n:], y[:n], y[n:]
    out = {"no column": fit_auc(Xa, ya, Xb, yb)}
    for k in cardinalities:
        ids = np.random.default_rng(k).integers(0, k, 2 * n)  # generated: an ID with no information
        ida, idb = ids[:n], ids[n:]
        counts = np.bincount(ida, minlength=k)
        measured = float(np.mean(counts[ida] == 1))
        formula = (1 - 1 / k) ** (n - 1)
        ts = greedy(ida, ya, ida)
        column_auc = float(roc_auc_score(ya, ts))
        test_greedy = fit_auc(np.c_[Xa, ts], ya, np.c_[Xb, greedy(ida, ya, idb)], yb)
        test_ordered = fit_auc(np.c_[Xa, ordered_ts(ida, ya)], ya, np.c_[Xb, greedy(ida, ya, idb)], yb)
        out[k] = (measured, float(formula), column_auc, test_greedy, test_ordered)
    return out


if __name__ == "__main__":
    for key, row in main().items():
        print(key, np.round(row, 4))
    print("singletons at K = 30000 over 200 other draws: mean and spread", np.round(singleton_spread(), 4))
