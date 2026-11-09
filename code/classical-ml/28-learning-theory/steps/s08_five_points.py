import numpy as np
from s07_shatter import rectangle_can, shattered

if __name__ == "__main__":
    rng = np.random.default_rng(0)
    tries, found = 100000, 0
    for _ in range(tries):
        P = rng.random((5, 2))
        found += shattered(P, rectangle_can)
    print(f"random sets of 5 points shattered by rectangles: {found} of {tries}")
    P = rng.random((5, 2))
    extremes = {int(P[:, 0].argmin()), int(P[:, 0].argmax()), int(P[:, 1].argmin()), int(P[:, 1].argmax())}
    labels = np.array([int(i in extremes) for i in range(5)])
    print(f"one set: extreme points {sorted(extremes)}; labeling {labels.tolist()}",
          f"possible: {rectangle_can(P, labels)}")
