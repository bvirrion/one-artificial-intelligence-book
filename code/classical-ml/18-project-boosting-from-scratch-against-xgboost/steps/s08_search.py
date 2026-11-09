import itertools

import numpy as np
import xgboost as xgb
from s02_binner_fixed import table
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold


def cv_auc(X, y, params, folds=3):
    """Mean AUC over folds, 100 rounds, for one setting of the knobs."""
    scores = []
    for a, b in StratifiedKFold(folds, shuffle=True, random_state=0).split(X, y):
        model = xgb.XGBClassifier(n_estimators=100, n_jobs=1, **params).fit(X[a], y[a])
        scores.append(roc_auc_score(y[b], model.predict_proba(X[b])[:, 1]))
    return float(np.mean(scores))


GRID = {"max_depth": [3, 6], "learning_rate": [0.05, 0.3], "reg_lambda": [1.0, 10.0], "subsample": [0.7, 1.0]}


def random_settings(n, seed=0):
    rng = np.random.default_rng(seed)
    return [{"max_depth": int(rng.integers(2, 9)), "learning_rate": float(10 ** rng.uniform(-2, -0.3)),
             "reg_lambda": float(10 ** rng.uniform(-1, 2)), "subsample": float(rng.uniform(0.5, 1.0))}
            for _ in range(n)]


if __name__ == "__main__":
    X, y = table()
    Xa, ya = X[:4000], y[:4000]
    grid = [dict(zip(GRID, values, strict=True)) for values in itertools.product(*GRID.values())]
    for name, settings in (("grid", grid), ("random", random_settings(16))):
        scores = [cv_auc(Xa, ya, s) for s in settings]
        best = settings[int(np.argmax(scores))]
        tried = ", ".join(f"{k} {len({round(s[k], 4) for s in settings})}" for k in GRID)
        print(f"{name}: 16 settings, best CV AUC {max(scores):.4f}")
        print(f"    distinct values tried: {tried}")
        print("    best: " + ", ".join(f"{k} {v:.3g}" for k, v in best.items()))
