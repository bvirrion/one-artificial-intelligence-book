import numpy as np
from sklearn.ensemble import RandomForestClassifier

NAMES = ["strong", "medium", "weak", "coin with signal", "noise, continuous", "noise, coin"]


def table(n=2000, seed=0):
    """Generated: log-odds 1.5, 0.8 and 0.3 times three columns, plus or minus 0.6 for a coin; two noise columns."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 3))
    coin = rng.integers(0, 2, n)
    logit = 1.5 * x[:, 0] + 0.8 * x[:, 1] + 0.3 * x[:, 2] + 0.6 * (2 * coin - 1)
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    return np.c_[x, coin, rng.normal(size=n), rng.integers(0, 2, n)], y


def fitted(X, y):
    return RandomForestClassifier(n_estimators=300, random_state=0).fit(X, y)


if __name__ == "__main__":
    Xa, ya = table()
    forest = fitted(Xa, ya)
    print("impurity importance")
    for j in np.argsort(-forest.feature_importances_):
        print(f"  {NAMES[j]:18s} {forest.feature_importances_[j]:.3f}")
