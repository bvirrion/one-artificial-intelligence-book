import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier


def sensors(seed=0, batches=10, per_batch=200, columns=16):
    """A generated sensor array smelling two gases. We plant two things: batches drift, and each has its own mix."""
    rng = np.random.default_rng(seed)
    drift_direction = rng.normal(size=(batches, columns))
    signal = rng.normal(size=columns)
    mix = rng.uniform(0.1, 0.9, batches)
    X, y, batch = [], [], []
    for b in range(batches):
        label = (rng.random(per_batch) < mix[b]).astype(int)
        shift = np.cumsum(drift_direction, axis=0)[b] * 0.8
        gain = 1 - 0.07 * b
        X.append(rng.normal(size=(per_batch, columns)) + gain * np.outer(2 * label - 1, signal) * 0.5 + shift)
        y.append(label)
        batch.append(np.full(per_batch, b))
    return np.vstack(X), np.concatenate(y), np.concatenate(batch)


def accuracy(X, y, train, test):
    model = HistGradientBoostingClassifier(max_iter=60, random_state=0).fit(X[train], y[train])
    return model.score(X[test], y[test])


if __name__ == "__main__":
    X, y, batch = sensors()
    order = np.random.default_rng(0).permutation(len(y))
    cut = 3 * len(y) // 4
    print(f"random split, all batches      accuracy {accuracy(X, y, order[:cut], order[cut:]):.3f}")
    print(f"first five batches to last five accuracy {accuracy(X, y, batch < 5, batch >= 5):.3f}")
