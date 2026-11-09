"""Exercise 2: two baselines for one-hot weather: other coefficients, the same predictions."""
import common  # noqa: F401
import numpy as np
from s01_rentals import make_rentals
from s03_scores import fit


def main():
    table = make_rentals()
    temp, weather, count = table["temp"], table["weather"], table["count"]
    one = np.ones_like(temp)
    a = np.column_stack([one, temp, weather == 1, weather == 2]).astype(float)
    b = np.column_stack([one, temp, weather == 0, weather == 1]).astype(float)
    wa, wb = fit(a, count), fit(b, count)
    return wa, wb, float(np.abs(a @ wa - b @ wb).max())


if __name__ == "__main__":
    wa, wb, gap = main()
    print("clear as baseline", np.round(wa).astype(int))
    print("rainy as baseline", np.round(wb).astype(int))
    print(f"largest gap between predictions {gap:.2e}")
