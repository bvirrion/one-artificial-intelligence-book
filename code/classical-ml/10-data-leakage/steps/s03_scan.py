import numpy as np
from s01_rentals import r2, random_split, rentals


def scan(frame, features, train, test):
    """Score each feature alone: a single column should not know the answer."""
    return sorted(((r2(frame, [f], train, test), f) for f in features), reverse=True)


if __name__ == "__main__":
    frame = rentals()
    train, test = random_split(len(frame))
    frame["noise"] = np.random.default_rng(1).normal(size=len(frame))
    for score, name in scan(frame, ["hour", "weekday", "temp", "year", "noise", "casual", "registered"], train, test):
        print(f"{name:12s} alone R^2 {score:7.3f}")
