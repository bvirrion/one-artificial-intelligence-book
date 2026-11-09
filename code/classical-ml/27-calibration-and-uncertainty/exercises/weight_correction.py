"""Exercise 4: weighting the positive rows by w moves a logistic model's intercept by log w, and nothing else."""
import numpy as np
from sklearn.linear_model import LogisticRegression


def main():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(200000, 2))
    y = (rng.random(200000) < 1 / (1 + np.exp(-(-1.0 + x @ np.array([1.5, -0.5]))))).astype(int)
    plain = LogisticRegression(C=1e6).fit(x, y)
    weighted = LogisticRegression(C=1e6).fit(x, y, sample_weight=np.where(y == 1, 4.0, 1.0))
    p = weighted.predict_proba(x)[:, 1]
    back = p / (p + 4.0 * (1 - p))
    return (round(weighted.intercept_[0] - plain.intercept_[0], 3), round(np.log(4), 3),
            round(np.abs(weighted.coef_ - plain.coef_).max(), 3),
            round(np.abs(back - plain.predict_proba(x)[:, 1]).max(), 4))


if __name__ == "__main__":
    print(main())
