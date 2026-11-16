"""Ch. 27's evaluation helpers.

    by_patient(r, frac, seed) -> boolean mask: training visits, whole patients at a time
    auc(y, p) -> the area under the ROC curve
    auc_ci(y, p, groups, n=200) -> (AUC, low, high): 95 % interval by resampling patients
    model(r, mask, features) -> fitted gradient-boosted trees (scikit-learn)
    risk(m, r, features) -> predicted probabilities
"""
import numpy as np
from records import FEATURES, matrix
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score


def by_patient(r, frac=0.8, seed=0):
    key = np.char.add(r["site"].astype(str), r["patient"].astype(str))
    ids = np.unique(key)
    train = np.random.default_rng(seed).permutation(ids)[:int(frac * len(ids))]
    return np.isin(key, train)


def auc(y, p):
    return roc_auc_score(y, p)


def auc_ci(y, p, groups, n=200, seed=0):
    ids, inverse = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(inverse == k) for k in range(len(ids))]
    rng, values = np.random.default_rng(seed), []
    for _ in range(n):
        take = np.concatenate([members[k] for k in rng.integers(0, len(ids), len(ids))])
        if 0 < y[take].sum() < len(take):
            values.append(roc_auc_score(y[take], p[take]))
    return roc_auc_score(y, p), *np.percentile(values, [2.5, 97.5])


def model(r, mask, features=FEATURES, target="label"):
    return HistGradientBoostingClassifier(random_state=0).fit(matrix(r, features)[mask],
                                                              r[target][mask])


def risk(m, r, features=FEATURES):
    return m.predict_proba(matrix(r, features))[:, 1]
