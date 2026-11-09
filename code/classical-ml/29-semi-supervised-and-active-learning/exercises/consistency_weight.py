"""Exercise 5: the consistency weight swept; mean test accuracy over 10 draws of 20 labels."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from s01_curve import digits, stratified  # noqa: E402
from s06_consistency import accuracy, train  # noqa: E402


def sweep(weights=(0, 0.3, 1, 3, 10), seeds=10):
    (Xp, yp), (Xt, yt) = digits()
    return {w: round(float(np.mean([accuracy(train(Xp, stratified(yp, 2, s), yp, w, seed=s), Xt, yt)
                                    for s in range(seeds)])), 3) for w in weights}


if __name__ == "__main__":
    print(sweep())
