"""Exercise 3: the noise variance 0.0625 under every test error, and what degree 3 adds to it for good."""
import common  # noqa: F401
import numpy as np
from s06_validation import mse, sample


def main():
    rng = np.random.default_rng(12)
    x_new, y_new = sample(200000, rng)
    truth = np.mean((np.sin(2 * np.pi * x_new) - y_new) ** 2)
    rows = [("the sine itself", truth)]
    x, y = sample(200000, rng)
    for degree in (1, 3, 5):
        rows.append((f"degree {degree}", mse(np.polyfit(x, y, degree), x_new, y_new)))
    return rows


if __name__ == "__main__":
    for name, value in main():
        print(f"{name:16s} {value:.4f}")
