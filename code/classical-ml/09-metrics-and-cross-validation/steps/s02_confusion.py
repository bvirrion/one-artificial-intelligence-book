import numpy as np
from s01_always_no import faults
from sklearn.linear_model import LogisticRegression


def scored(prevalence=0.005, n=20000, seed=0):
    """Fit on one log and score another, from the same source."""
    X, y = faults(n, prevalence, seed)
    X_new, y_new = faults(n, prevalence, seed + 1)
    return y_new, LogisticRegression().fit(X, y).predict_proba(X_new)[:, 1]


def confusion(y, guess):
    return (int(np.sum((guess == 1) & (y == 1))), int(np.sum((guess == 1) & (y == 0))),
            int(np.sum((guess == 0) & (y == 1))), int(np.sum((guess == 0) & (y == 0))))


if __name__ == "__main__":
    y, score = scored()
    tp, fp, fn, tn = confusion(y, score >= 0.5)
    print(f"true positives {tp}  false positives {fp}")
    print(f"false negatives {fn}  true negatives {tn}")
    print(f"accuracy {(tp + tn) / len(y):.4f}")
