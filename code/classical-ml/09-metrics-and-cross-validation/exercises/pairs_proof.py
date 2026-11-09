"""Exercise 3: a small case of the trapezoid equalling the pair count, with ties."""
import common  # noqa: F401
import numpy as np
from s05_roc import auc_pairs
from sklearn.metrics import roc_auc_score


def main():
    y = np.array([1, 0, 1, 0, 1, 0])
    s = np.array([0.9, 0.8, 0.8, 0.3, 0.2, 0.1])
    return float(auc_pairs(y, s)), float(roc_auc_score(y, s))


if __name__ == "__main__":
    print(main())
