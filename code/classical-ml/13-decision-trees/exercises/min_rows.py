"""Exercise 5: stopping early (a minimum node size) against pruning, on the noisy table of the pruning step."""
import numpy as np
from s03_grow import grow
from s04_predict import leaves, predict
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split


def main():
    X, y = load_breast_cancer(return_X_y=True)
    Xa, Xr, ya, yr = train_test_split(X, y, test_size=0.4, random_state=0, stratify=y)
    Xv, Xt, yv, yt = train_test_split(Xr, yr, test_size=0.5, random_state=0, stratify=yr)
    flip = np.random.default_rng(0).random(len(ya)) < 0.1
    ya = np.where(flip, 1 - ya, ya)
    classes = np.unique(y)
    rows = []
    for m in (2, 5, 10, 20, 40, 80):
        tree = grow(Xa, ya, classes, min_rows=m)
        rows.append((m, leaves(tree), float(np.mean(predict(tree, Xv, classes) == yv)),
                     float(np.mean(predict(tree, Xt, classes) == yt))))
    return rows


if __name__ == "__main__":
    for row in main():
        print(row)
