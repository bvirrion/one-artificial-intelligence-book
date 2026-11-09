"""Exercise 4: how much a test score moves with the size of the test set."""
import common  # noqa: F401
import numpy as np
from s06_validation import mse, sample


def main():
    rng = np.random.default_rng(13)
    x, y = sample(30, rng)
    fit = np.polyfit(x, y, 3)
    out = []
    for m in (10, 100, 1000, 10000):
        scores = [mse(fit, *sample(m, rng)) for _ in range(500)]
        out.append((m, float(np.mean(scores)), float(np.std(scores))))
    return out


if __name__ == "__main__":
    for m, mean, spread in main():
        print(f"m = {m:5d}  mean {mean:.4f}  spread {spread:.4f}  spread x sqrt(m) {spread * m**0.5:.3f}")
