"""Exercise 2: how noisy must a proxy of the target be before the scan stops seeing it?"""
import common  # noqa: F401
import numpy as np
from s01_rentals import r2, random_split, rentals


def main():
    frame = rentals()
    train, test = random_split(len(frame))
    rng = np.random.default_rng(3)
    rows = []
    for sd in (0, 10, 30, 60, 100, 300):
        frame["proxy"] = frame["count"] + rng.normal(0, sd, len(frame)) if sd else frame["count"]
        full = r2(frame, ["hour", "weekday", "temp", "year", "proxy"], train, test)
        rows.append((sd, r2(frame, ["proxy"], train, test), full))
    return rows


if __name__ == "__main__":
    print("noise sd  proxy alone  with honest features")
    for row in main():
        print(f"{row[0]:8d} {row[1]:12.3f} {row[2]:21.3f}")
