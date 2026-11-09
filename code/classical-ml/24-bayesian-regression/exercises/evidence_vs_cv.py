"""Exercise 5: the prior scale chosen by the evidence and the ridge penalty chosen by cross-validation, on 50 points."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from s05_predictive import NOISE, features, make_data  # noqa: E402
from s10_evidence import GRID, log_evidence  # noqa: E402
from sklearn.linear_model import RidgeCV  # noqa: E402


def main():
    x, y = make_data(50)
    Phi = features(x)
    by_evidence = GRID[np.argmax([log_evidence(Phi, y, NOISE, p) for p in GRID])]
    cv = RidgeCV(alphas=NOISE**2 / GRID**2, fit_intercept=False, cv=5).fit(Phi, y)
    by_cv = NOISE / np.sqrt(cv.alpha_)  # the prior sd that this penalty implies
    return round(float(by_evidence), 3), round(float(by_cv), 3), tuple(np.round(cv.coef_, 3).tolist())


if __name__ == "__main__":
    print(main())
