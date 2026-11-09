import numpy as np
from s02_confusion import scored


def roc(y, score):
    """False-positive and true-positive rates at every threshold, highest score first."""
    order = np.argsort(-score, kind="stable")
    hits = np.cumsum(y[order])
    falses = np.cumsum(1 - y[order])
    last = np.r_[np.diff(score[order]) != 0, True]  # tied scores move together: one threshold, one point
    return np.r_[0, falses[last] / falses[-1]], np.r_[0, hits[last] / hits[-1]]


def auc_trapezoid(y, score):
    fpr, tpr = roc(y, score)
    return np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2)


def auc_pairs(y, score):
    """The share of (fault, healthy) pairs where the fault scores higher, ties counting half."""
    positive, negative = np.sort(score[y == 1]), np.sort(score[y == 0])
    below = np.searchsorted(negative, positive, side="left")
    equal = np.searchsorted(negative, positive, side="right") - below
    return np.mean((below + equal / 2) / negative.size)


if __name__ == "__main__":
    y, score = scored()
    print(f"AUC by trapezoids {auc_trapezoid(y, score):.6f}")
    print(f"AUC by pairs      {auc_pairs(y, score):.6f}")
