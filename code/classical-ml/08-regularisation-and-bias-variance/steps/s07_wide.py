import numpy as np
from s01_explode import mse
from s02_ridge import ridge
from s06_coordinate import lasso


def wide_table(seed=0, n=50, p=200, active=5):
    """More columns than rows, and only the first few matter. Generated."""
    rng = np.random.default_rng(seed)
    truth = np.zeros(p)
    truth[:active] = 2.0
    X, X_new = rng.normal(size=(n, p)), rng.normal(size=(1000, p))
    return X, X @ truth + rng.normal(0, 1, n), X_new, X_new @ truth + rng.normal(0, 1, 1000)


if __name__ == "__main__":
    X, y, X_new, y_new = wide_table()
    print("best test error of the mean alone", round(float(np.var(y_new)), 2))
    for strength in (0.1, 1.0, 10.0, 100.0):
        w, b = ridge(X, y, strength)
        print(f"ridge strength {strength:6.1f}: test {mse(w, b, X_new, y_new):6.2f}  nonzero {int(np.sum(w != 0))}")
    for strength in (0.03, 0.1, 0.3, 1.0):
        w, b, _ = lasso(X, y, strength)
        kept, found = int(np.sum(w != 0)), int(np.sum(w[:5] != 0))
        test = mse(w, b, X_new, y_new)
        print(f"lasso strength {strength:6.2f}: test {test:6.2f}  nonzero {kept}  true found {found}")
