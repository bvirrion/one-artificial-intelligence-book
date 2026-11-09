"""Exercise 3: the fake AUC against the number of noise columns and the number of rows."""
import common  # noqa: F401
import numpy as np
from s08_selected import noise, selected_first


def fake(rows, columns, seeds=5):
    return float(np.mean([selected_first(*noise(seed, rows, columns)) for seed in range(seeds)]))


if __name__ == "__main__":
    print("columns  100 rows  400 rows")
    for columns in (50, 100, 500, 1000, 5000):
        print(f"{columns:7d} {fake(100, columns):9.3f} {fake(400, columns):9.3f}")
