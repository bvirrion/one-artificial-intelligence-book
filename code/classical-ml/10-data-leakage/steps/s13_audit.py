import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, KFold, cross_val_score


def alone(X, y, train, test):
    """The best AUC of any one column, by itself."""
    def one(c):
        small = HistGradientBoostingClassifier(max_iter=30, random_state=0).fit(X[train][:, [c]], y[train])
        return roc_auc_score(y[test], small.predict_proba(X[test][:, [c]])[:, 1])
    return max(one(c) for c in range(min(X.shape[1], 50)))


def train_against_test(X, train, test):
    """Adversarial validation: can a model tell a test row from a training row?"""
    rows, label = np.r_[train, test], np.r_[np.zeros(len(train)), np.ones(len(test))]
    order = np.random.default_rng(0).permutation(len(rows))
    half = len(order) // 2
    model = HistGradientBoostingClassifier(max_iter=50, random_state=0)
    model.fit(X[rows[order[:half]]], label[order[:half]])
    return roc_auc_score(label[order[half:]], model.predict_proba(X[rows[order[half:]]])[:, 1])


def copies(X, train, test):
    seen = {row.tobytes() for row in X[train]}
    return sum(row.tobytes() in seen for row in X[test])


def group_gap(X, y, groups):
    """A random split's AUC minus the AUC of a split by group. Needs someone to know the groups."""
    model = HistGradientBoostingClassifier(max_iter=50, random_state=0)
    plain = cross_val_score(model, X, y, cv=KFold(5, shuffle=True, random_state=0), scoring="roc_auc").mean()
    return plain - cross_val_score(model, X, y, cv=GroupKFold(5), groups=groups, scoring="roc_auc").mean()


def leak_audit(run, X, y, train, test, groups=None, seed=0):
    """Five checks. `run(X, y)` is the whole pipeline, preparation included, and returns its score."""
    shuffled = np.random.default_rng(seed).permutation(y)
    return {"alone": alone(X, y, train, test), "permuted": run(X, shuffled),
            "adversarial": train_against_test(X, train, test), "copies": copies(X, train, test),
            "group gap": 0.0 if groups is None else group_gap(X, y, groups)}


def flags(report, chance=0.5):
    found = []
    if report["alone"] > 0.9:
        found.append("column")
    if report["permuted"] > chance + 0.1:
        found.append("permutation")
    if report["adversarial"] > 0.7:
        found.append("shift")
    if report["group gap"] > 0.05:
        found.append("groups")
    if report["copies"]:
        found.append("copies")
    return found or ["none"]
