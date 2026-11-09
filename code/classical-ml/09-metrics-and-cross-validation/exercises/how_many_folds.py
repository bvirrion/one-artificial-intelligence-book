"""Exercises 5 and 6: k against the spread of the estimate; the spread between folds is not that spread."""
import common  # noqa: F401
import numpy as np
from s07_kfold import kfold
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def cv(X, y, k, seed):
    scores = []
    for a, b in kfold(len(y), k, seed):
        model = make_pipeline(StandardScaler(), LogisticRegression()).fit(X[a], y[a])
        scores.append(model.score(X[b], y[b]))
    return np.mean(scores), np.std(scores)


def main(repeats=10):
    X, y = load_breast_cancer(return_X_y=True)
    rows = []
    for k in (2, 5, 10):
        runs = [cv(X, y, k, seed) for seed in range(repeats)]
        means = [r[0] for r in runs]
        between = np.mean([r[1] for r in runs])
        rows.append((k, float(np.mean(means)), float(np.std(means)), float(between)))
    return rows


if __name__ == "__main__":
    for k, mean, spread, between in main():
        print(f"k {k:2d}  mean {mean:.4f}  spread over reseeds {spread:.4f}  spread between folds {between:.4f}")
