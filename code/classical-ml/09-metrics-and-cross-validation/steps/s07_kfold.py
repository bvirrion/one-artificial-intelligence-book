import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def kfold(n, k, seed=0):
    """Yield (train, test) index pairs: each row is tested exactly once."""
    order = np.random.default_rng(seed).permutation(n)
    for held in np.array_split(order, k):
        yield np.setdiff1d(order, held), held


if __name__ == "__main__":
    X, y = load_breast_cancer(return_X_y=True)
    scores = []
    for train, test in kfold(len(y), 5):
        model = make_pipeline(StandardScaler(), LogisticRegression()).fit(X[train], y[train])
        scores.append(model.score(X[test], y[test]))
    print("fold accuracies", np.round(scores, 3))
    print(f"mean {np.mean(scores):.3f}  spread between folds {np.std(scores):.3f}")
