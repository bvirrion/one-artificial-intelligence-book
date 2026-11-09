import numpy as np
from s05_predictive import NOISE, features, make_data, posterior, predictive
from s06_coverage import Z90, coverage

if __name__ == "__main__":
    at = np.array([2.0, 10.0])
    for assumed in (NOISE, NOISE / 2):  # the truth is NOISE; the second model believes half of it
        x, y = make_data()
        mean, cov = posterior(features(x), y, noise=assumed)
        half = Z90 * np.sqrt(predictive(at, mean, cov, noise=assumed)[1])
        hold = coverage(at, assumed_noise=assumed)
        print(f"assumed noise sd {assumed:.2f}: half-widths at x = 2 and 10 {np.round(half, 2)},"
              f" intervals hold {np.round(hold, 3)}")
