import numpy as np
from s09_stratify import stratified
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score


def fold_auc(X, y, pick, held):
    model = LogisticRegression(C=100.0, max_iter=2000).fit(X[pick], y[pick])
    return roc_auc_score(y[held], model.predict_proba(X[held])[:, 1])


def run(seed):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(400, 50))  # no column means anything
    y = (rng.random(400) < 0.1).astype(int)
    extra = rng.choice(np.where(y == 1)[0], size=len(y) - 2 * int(y.sum()))
    X_up, y_up = np.vstack([X, X[extra]]), np.r_[y, y[extra]]
    before = [fold_auc(X_up, y_up, np.setdiff1d(np.arange(len(y_up)), h), h) for h in stratified(y_up, 5)]
    inside = []
    for held in stratified(y, 5):
        train = np.setdiff1d(np.arange(len(y)), held)
        faults = train[y[train] == 1]
        pick = np.r_[train, rng.choice(faults, size=len(train) - 2 * len(faults))]
        inside.append(fold_auc(X, y, pick, held))
    return np.mean(before), np.mean(inside)


rows = np.array([run(seed) for seed in range(10)])
print("no column means anything, ten tables")
print(f"copies made before the split:          AUC {rows[:, 0].mean():.3f}")
print(f"copies made inside each training part: AUC {rows[:, 1].mean():.3f}")
