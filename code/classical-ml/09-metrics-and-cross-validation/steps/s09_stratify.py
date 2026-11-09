import numpy as np
from s01_always_no import faults
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score


def stratified(y, k, seed=0):
    """Deal each class's rows into the folds in turn, so every fold keeps the class shares."""
    rng = np.random.default_rng(seed)
    folds = [[] for _ in range(k)]
    start = 0
    for label in np.unique(y):
        for i, row in enumerate(rng.permutation(np.where(y == label)[0])):
            folds[(start + i) % k].append(row)
        start += np.sum(y == label) % k
    return [np.array(f) for f in folds]


if __name__ == "__main__":
    X, y = faults(200, 0.015, seed=5)
    folds = stratified(y, 3)
    for held in folds:
        train = np.setdiff1d(np.arange(len(y)), held)
        model = LogisticRegression().fit(X[train], y[train])
        auc = roc_auc_score(y[held], model.predict_proba(X[held])[:, 1])
        print(f"{int(y[held].sum())} faults in the test part, AUC {auc:.3f}")
