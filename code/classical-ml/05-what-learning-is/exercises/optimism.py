"""Exercise 7: the winner's validation score flatters it, and more so with more candidates."""
import warnings

import common  # noqa: F401
import numpy as np
from s06_validation import mse, sample


def main(datasets=500):
    rng = np.random.default_rng(15)
    x_new, y_new = sample(2000, rng)
    rows = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for top in (3, 5, 15):
            gaps = []
            for _ in range(datasets):
                x, y = sample(30, rng)
                fits = [np.polyfit(x[:20], y[:20], d) for d in range(3, top + 1)]
                scores = [mse(f, x[20:], y[20:]) for f in fits]
                best = int(np.argmin(scores))
                gaps.append(mse(fits[best], x_new, y_new) - scores[best])
            rows.append((top - 2, float(np.median(gaps))))
    return rows


if __name__ == "__main__":
    for candidates, gap in main():
        print(f"{candidates:2d} candidates: test error minus validation error, median {gap:+.4f}")
