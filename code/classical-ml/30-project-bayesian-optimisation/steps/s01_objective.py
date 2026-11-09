import json
import os
from pathlib import Path

import numpy as np
import xgboost as xgb
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold


def table(n=6000, seed=0):
    """Generated, wine-like, as in chapter 18: eleven measurements; good means a grade of 6 or more."""
    rng = np.random.default_rng(seed)
    alcohol = rng.normal(10.5, 1.1, n)
    volatile = rng.gamma(4.0, 0.13, n)
    sulphates = rng.lognormal(-0.5, 0.25, n)
    chlorides = rng.lognormal(-2.6, 0.45, n)
    sugar = rng.lognormal(1.0, 0.8, n)
    free = rng.gamma(3.0, 6.0, n)
    total = free * rng.uniform(2.0, 4.0, n)
    X = np.c_[rng.normal(8.0, 1.6, n), volatile, rng.beta(2, 5, n), sugar, chlorides, free, total,
              0.997 - 0.0009 * (alcohol - 10.5) + 0.0004 * np.log(sugar) + rng.normal(0, 0.0005, n),
              rng.normal(3.3, 0.15, n), sulphates, alcohol]
    grade = (5.6 + 0.9 * (alcohol - 10.5) - 2.0 * (volatile - 0.5) + 1.2 * np.tanh(4 * (sulphates - 0.6))
             - 0.6 * (chlorides > 0.12) - 0.4 * (np.abs(X[:, 8] - 3.3) > 0.2) * (alcohol > 11)
             + rng.normal(0, 0.7, n))
    X[rng.random(n) < 0.05, 2] = np.nan  # planted: 5 percent of the citric acid readings missing
    return X, (grade >= 6).astype(int)


X, Y = table()
SEARCH, TEST = slice(0, 2000), slice(4000, 6000)  # the search sees the first; nothing sees the second until the end
FOLDS = list(StratifiedKFold(3, shuffle=True, random_state=0).split(X[SEARCH], Y[SEARCH]))
KNOBS = [("learning_rate", 1e-3, 1.0), ("max_depth", 1, 10), ("min_child_weight", 0.1, 10**2.5),
         ("reg_lambda", 1e-2, 1e3)]
CACHE = Path(__file__).resolve().parents[4] / ".lab-cache" / "classical-ml-30" / "objective.json"


def settings(u, log=True):
    """A point of the unit cube to the four knobs: depth in ten equal steps, the others on log scales."""
    out = {}
    for (name, low, high), t in zip(KNOBS, u, strict=False):  # coordinates past the fourth change nothing
        if name == "max_depth":
            out[name] = 1 + min(int(10 * t), 9)
        else:
            out[name] = float(low * (high / low) ** t if log else low + (high - low) * t)
    return out


def cv_auc(params, rounds=50):
    """Mean AUC over the three folds of the search rows."""
    Xs, ys = X[SEARCH], Y[SEARCH]
    scores = []
    for a, b in FOLDS:
        model = xgb.XGBClassifier(n_estimators=rounds, n_jobs=1, **params).fit(Xs[a], ys[a])
        scores.append(roc_auc_score(ys[b], model.predict_proba(Xs[b])[:, 1]))
    return float(np.mean(scores))


MEMO = json.loads(CACHE.read_text()) if CACHE.exists() else {}


def objective(u, log=True):
    """The cross-validated AUC at a point of the cube; a setting tried before comes from the cache."""
    params = settings(u, log)
    key = repr(sorted((k, round(v, 12)) for k, v in params.items()))
    if key not in MEMO:
        MEMO[key] = cv_auc(params)
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        tmp = CACHE.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps(MEMO))
        os.replace(tmp, CACHE)
    return MEMO[key]


if __name__ == "__main__":
    print(f"generated table: {len(Y)} rows, {X.shape[1]} columns, {Y.mean():.1%} good")
    print("search: rows 0-1999 in 3 folds; final test: rows 4000-5999; 50 rounds per fit")
    for name, low, high in KNOBS:
        print(f"    {name:17s} {low:g} to {high:.4g}" + ("" if name == "max_depth" else ", log scale"))
    defaults = {"learning_rate": 0.3, "max_depth": 6, "min_child_weight": 1.0, "reg_lambda": 1.0}
    print(f"library defaults: CV AUC {cv_auc(defaults):.4f}")
    centre = settings([0.5] * 4)
    print(f"centre of the cube: CV AUC {objective([0.5] * 4):.4f} at "
          + ", ".join(f"{k} {v:.3g}" for k, v in centre.items()))
