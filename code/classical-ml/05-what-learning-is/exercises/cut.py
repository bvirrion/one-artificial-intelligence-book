"""Exercises 5 and 6: where to cut, and whether to refit on everything after choosing."""
import warnings

import common  # noqa: F401
import numpy as np
from s06_validation import mse, sample


def choose(x, y, cut):
    errors = []
    for degree in range(0, 16):
        fit = np.polyfit(x[:cut], y[:cut], degree)
        errors.append(mse(fit, x[cut:], y[cut:]))
    return int(np.argmin(errors))


def main(datasets=300, n=30):
    rng = np.random.default_rng(14)
    x_new, y_new = sample(2000, rng)
    rows = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for cut in (5, 10, 15, 20, 25, 28):
            refit, kept, chosen = [], [], []
            for _ in range(datasets):
                x, y = sample(n, rng)
                degree = choose(x, y, cut)
                chosen.append(degree)
                refit.append(mse(np.polyfit(x, y, degree), x_new, y_new))
                kept.append(mse(np.polyfit(x[:cut], y[:cut], degree), x_new, y_new))
            high = float(np.mean(np.array(chosen) > 9))
            rows.append((cut, float(np.median(refit)), float(np.median(kept)), float(np.mean(chosen)), high))
    return rows


if __name__ == "__main__":
    print("train points  refit on all  fit on train only  mean degree  share above 9")
    for cut, refit, kept, degree, high in main():
        print(f"{cut:12d} {refit:13.4f} {kept:18.4f} {degree:12.2f} {high:14.2f}")
