import numpy as np
from s01_rentals import make_rentals


def split(n, seed=0, share=0.75):
    """Shuffled indices of a training part and a test part."""
    order = np.random.default_rng(seed).permutation(n)
    cut = int(n * share)
    return order[:cut], order[cut:]


def fit(X, y):
    return np.linalg.lstsq(X, y, rcond=None)[0]


def scores(X, y, w):
    mse = np.mean((X @ w - y) ** 2)
    return mse, 1 - mse / np.var(y)


if __name__ == "__main__":
    table = make_rentals()
    temp, count = table["temp"], table["count"]
    X = np.column_stack([np.ones_like(temp), temp])
    train, test = split(len(count))
    w = fit(X[train], count[train])
    print(f"count = {w[0]:.0f} + {w[1]:.0f} * temp")
    for name, part in (("train", train), ("test", test)):
        mse, r2 = scores(X[part], count[part], w)
        print(f"{name:5s} RMSE {mse**0.5:6.0f}  R2 {r2:.3f}")
