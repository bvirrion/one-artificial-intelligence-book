"""Exercise 1: R-squared below zero, and the identity behind it."""
import common  # noqa: F401
import numpy as np
from s01_rentals import make_rentals
from s03_scores import fit, scores


def main():
    table = make_rentals()
    temp, count = table["temp"], table["count"]
    X = np.column_stack([np.ones_like(temp), temp])
    cold = temp < 0.3
    w = fit(X[cold], count[cold])
    mse, r2 = scores(X[~cold], count[~cold], w)
    constant = np.mean((count[cold].mean() - count[~cold]) ** 2)
    return float(mse**0.5), float(r2), float(1 - constant / np.var(count[~cold]))


if __name__ == "__main__":
    rmse, r2, constant_r2 = main()
    print(f"RMSE {rmse:.0f}, R2 {r2:.3f}; the cold days' mean as a constant prediction: R2 {constant_r2:.3f}")
