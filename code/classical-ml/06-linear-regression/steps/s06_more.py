import numpy as np
from s01_rentals import make_rentals
from s03_scores import fit, scores, split


def design(table):
    """Intercept, temperature and its square, year, working day, and weather one-hot with one level dropped."""
    temp = table["temp"]
    weather = table["weather"]
    columns = [np.ones_like(temp), temp, temp**2, table["year"], table["workday"], weather == 1, weather == 2]
    return np.column_stack(columns).astype(float)


NAMES = ["intercept", "temp", "temp^2", "year", "workday", "misty", "rainy"]

if __name__ == "__main__":
    table = make_rentals()
    X, count = design(table), table["count"]
    train, test = split(len(count))
    w = fit(X[train], count[train])
    mse, r2 = scores(X[test], count[test], w)
    print(f"test RMSE {mse**0.5:.0f}  R2 {r2:.3f}")
    for name, value in zip(NAMES, w, strict=True):
        print(f"{name:10s} {value:8.0f}")
