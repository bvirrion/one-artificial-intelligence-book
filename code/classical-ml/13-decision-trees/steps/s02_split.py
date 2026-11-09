import numpy as np
from sklearn.datasets import load_wine


def best_split(X, y, classes):
    """The best (gain, column, threshold) by Gini, sweeping each column once in sorted order."""
    n = len(y)
    onehot = (y[:, None] == classes[None, :]).astype(float)
    parent = 1 - np.sum((onehot.sum(axis=0) / n) ** 2)
    best = (0.0, None, None)
    for j in range(X.shape[1]):
        order = np.argsort(X[:, j], kind="stable")
        xs, left = X[order, j], np.cumsum(onehot[order], axis=0)[:-1]
        right = onehot.sum(axis=0) - left
        nl = np.arange(1, n)[:, None]
        impurity = (nl[:, 0] * (1 - np.sum((left / nl) ** 2, axis=1))
                    + (n - nl[:, 0]) * (1 - np.sum((right / (n - nl)) ** 2, axis=1))) / n
        impurity[xs[1:] == xs[:-1]] = np.inf  # a threshold can only fall between two different values
        i = int(np.argmin(impurity))
        if parent - impurity[i] > best[0]:
            best = (float(parent - impurity[i]), j, float((xs[i] + xs[i + 1]) / 2))
    return best


if __name__ == "__main__":
    data = load_wine()
    gain, j, threshold = best_split(data.data, data.target, np.unique(data.target))
    print(f"best first question: {data.feature_names[j]} <= {threshold:.3f}, Gini gain {gain:.3f}")
