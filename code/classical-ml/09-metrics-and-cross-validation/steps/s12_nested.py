import numpy as np
from s07_kfold import kfold
from s11_tune_report import best_on, centroid_accuracy, noise_table


def nested(X, y, subsets, seed=0):
    """Each outer fold tunes on its own training part alone, and is scored once."""
    out = []
    for train, test in kfold(len(y), 5, seed):
        inner = list(kfold(len(train), 5, seed + 1))
        subset, _ = best_on(X[train], y[train], subsets, inner)
        out.append(centroid_accuracy(X[:, subset], y, train, test))
    return float(np.mean(out))


def table(sizes=(1, 3, 10, 30, 100, 300), tables=30):
    rows = []
    for size in sizes:
        plain, deep = [], []
        for seed in range(tables):
            X, y = noise_table(seed)
            rng = np.random.default_rng(seed + 100)
            subsets = [rng.choice(200, 5, replace=False) for _ in range(size)]
            plain.append(best_on(X, y, subsets, list(kfold(len(y), 5)))[1])
            deep.append(nested(X, y, subsets))
        rows.append((size, float(np.mean(plain)), float(np.mean(deep))))
    return rows


if __name__ == "__main__":
    print("candidates  same folds  nested")
    for size, plain, deep in table():
        print(f"{size:10d} {plain:11.3f} {deep:7.3f}")
