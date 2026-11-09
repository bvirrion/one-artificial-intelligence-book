import numpy as np
from s02_confusion import scored
from s05_roc import auc_pairs


def precision_recall(y, score):
    order = np.argsort(-score, kind="stable")
    hits = np.cumsum(y[order])
    return hits / np.arange(1, len(y) + 1), hits / hits[-1]


def average_precision(y, score):
    precision, recall = precision_recall(y, score)
    return np.sum(np.diff(np.r_[0, recall]) * precision)


if __name__ == "__main__":
    print("prevalence    AUC  average precision  precision at recall 0.5")
    for prevalence in (0.5, 0.05, 0.005):
        y, score = scored(prevalence, n=40000)
        precision, recall = precision_recall(y, score)
        at_half = precision[np.searchsorted(recall, 0.5)]
        print(f"{prevalence:10.3f} {auc_pairs(y, score):6.3f} {average_precision(y, score):18.3f} {at_half:24.3f}")
