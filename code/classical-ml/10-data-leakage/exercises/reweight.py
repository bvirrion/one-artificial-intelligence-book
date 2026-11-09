"""Exercise 8: from telling test from train to correcting the estimate. Importance weights from a classifier."""
import common  # noqa: F401
import numpy as np
from sklearn.linear_model import LinearRegression, LogisticRegression


def draw(rng, n, mean):
    x = rng.normal(mean, 1, n)
    return x, x**2 + rng.normal(0, 0.3, n)  # a straight line cannot fit this, so the error depends on where x falls


def main(seeds=50, n=4000):
    plain, weighted, truth = [], [], []
    for seed in range(seeds):
        rng = np.random.default_rng(seed)
        x, y = draw(rng, n, 0.0)
        new_x, new_y = draw(rng, n, 1.0)
        half = n // 2
        model = LinearRegression().fit(x[:half, None], y[:half])
        errors = (y[half:] - model.predict(x[half:, None])) ** 2
        side = LogisticRegression().fit(np.r_[x, new_x][:, None], np.r_[np.zeros(n), np.ones(n)])
        p = side.predict_proba(x[half:, None])[:, 1]
        weights = p / (1 - p)
        plain.append(errors.mean())
        weighted.append(np.sum(weights * errors) / np.sum(weights))
        truth.append(np.mean((new_y - model.predict(new_x[:, None])) ** 2))
    return float(np.mean(plain)), float(np.mean(weighted)), float(np.mean(truth))


if __name__ == "__main__":
    print("validation error {:.2f}  reweighted {:.2f}  on the shifted rows {:.2f}".format(*main()))
