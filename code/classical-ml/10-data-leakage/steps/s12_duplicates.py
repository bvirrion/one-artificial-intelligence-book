import numpy as np
from sklearn.ensemble import RandomForestClassifier


def with_copies(share, seed=0, rows=1000, columns=8):
    """Labels and features share no signal. A share of the rows was recorded twice."""
    rng = np.random.default_rng(seed)
    X, y = rng.normal(size=(rows, columns)), rng.integers(0, 2, rows)
    copies = rng.choice(rows, int(share * rows), replace=False)
    return np.r_[X, X[copies]], np.r_[y, y[copies]]


if __name__ == "__main__":
    print("copied rows  accuracy, random split")
    for share in (0.0, 0.1, 0.3, 0.5, 1.0):
        scores = []
        for seed in range(5):
            X, y = with_copies(share, seed)
            order = np.random.default_rng(seed).permutation(len(y))
            cut = 3 * len(y) // 4
            model = RandomForestClassifier(n_estimators=100, random_state=0, n_jobs=1)
            model.fit(X[order[:cut]], y[order[:cut]])
            scores.append(model.score(X[order[cut:]], y[order[cut:]]))
        print(f"{share:10.0%} {np.mean(scores):10.3f}")
