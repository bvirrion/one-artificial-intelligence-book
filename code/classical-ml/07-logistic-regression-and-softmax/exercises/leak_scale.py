"""Exercise 4: scale from the training part, from all rows, or from each part on its own."""
import common  # noqa: F401
import numpy as np
from s04_descent import descend
from s06_scale import standardise, table


def accuracy(X, y, X_new, y_new):
    w, b = descend(X, y, rate=0.5, steps=500)
    return float(np.mean((X_new @ w + b > 0) == y_new))


def main():
    X_raw, y, X_new_raw, y_new = table()
    a = accuracy(*_pair(standardise(X_raw, X_new_raw), y, y_new))
    both = np.vstack([X_raw, X_new_raw])
    mean, scale = both.mean(axis=0), both.std(axis=0)
    b = accuracy((X_raw - mean) / scale, y, (X_new_raw - mean) / scale, y_new)
    alone = (X_new_raw - X_new_raw.mean(axis=0)) / X_new_raw.std(axis=0)
    c = accuracy(standardise(X_raw, X_new_raw)[0], y, alone, y_new)
    single = alone[:1]
    return a, b, c, single.shape[0]


def _pair(pair, y, y_new):
    return pair[0], y, pair[1], y_new


if __name__ == "__main__":
    a, b, c, _ = main()
    print(f"train only {a:.3f}; all rows {b:.3f}; test scaled by itself {c:.3f}")
