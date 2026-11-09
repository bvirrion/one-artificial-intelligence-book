import numpy as np
from s01_rentals import HONEST, r2, random_split, rentals


def time_split(n):
    """The first three quarters of the log to fit, the last quarter to score."""
    return np.arange(3 * n // 4), np.arange(3 * n // 4, n)


if __name__ == "__main__":
    frame = rentals()
    frame["next_hour"] = frame["count"].shift(-1).fillna(0)
    rand, later = random_split(len(frame)), time_split(len(frame))
    print("features                   random split  split in time")
    for name, cols in [("honest", HONEST), ("no year", ["hour", "weekday", "temp"]),
                       ("plus next hour", HONEST + ["next_hour"])]:
        print(f"{name:26s} {r2(frame, cols, *rand):12.3f} {r2(frame, cols, *later):14.3f}")
    cold = (frame["year"] == 1) & (frame["temp"] < 8)
    print("cold rows of year 1: in the fit", int(cold.iloc[later[0]].sum()), " scored", int(cold.iloc[later[1]].sum()))
