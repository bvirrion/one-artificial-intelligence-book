"""Zero covariance, and not independent."""
import numpy as np


def run(seed=0, n=1_000_000):
    rng = np.random.default_rng(seed)
    x = rng.integers(-1, 2, size=n).astype(float)
    y = x ** 2
    return ((x - x.mean()) * (y - y.mean())).mean(), (y[x == 0] == 0).mean(), (y == 0).mean()


if __name__ == "__main__":
    cov, given, plain = run()
    print(f"Cov(x, x^2) {cov:.4f}  P(y = 0 | x = 0) {given:.3f}  P(y = 0) {plain:.4f}")
