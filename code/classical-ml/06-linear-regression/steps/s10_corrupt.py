import numpy as np
from s01_rentals import make_rentals
from s03_scores import fit, scores, split


def huber_fit(X, y, delta, steps=50):
    """Reweighted least squares: a point past delta gets weight delta / |residual|."""
    w = fit(X, y)
    for _ in range(steps):
        residual = np.abs(y - X @ w)
        weight = np.where(residual <= delta, 1.0, delta / np.maximum(residual, 1e-12))
        root = np.sqrt(weight)
        w = fit(X * root[:, None], y * root)
    return w


if __name__ == "__main__":
    table = make_rentals()
    temp, count = table["temp"], table["count"].copy()
    X = np.column_stack([np.ones_like(temp), temp])
    train, test = split(len(count))
    rows = [("least squares, clean", fit(X[train], count[train]))]
    rows += [("Huber, clean", huber_fit(X[train], count[train], 1000.0))]
    day = train[np.argmax(temp[train])]
    count[day] *= 10  # one extra digit, on the hottest day
    rows += [("least squares, one bad row", fit(X[train], count[train]))]
    rows += [("Huber, one bad row", huber_fit(X[train], count[train], 1000.0))]
    for name, w in rows:
        mse, r2 = scores(X[test], count[test], w)
        print(f"{name:27s} slope {w[1]:6.0f}  test RMSE {mse**0.5:5.0f}  test R2 {r2:.3f}")
