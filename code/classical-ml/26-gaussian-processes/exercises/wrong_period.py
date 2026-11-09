"""Exercise 6: a periodic kernel with the period slightly wrong; the forecast drifts out of phase."""
import numpy as np
from s05_noise import condition
from s09_kernels import periodic


def main():
    rng = np.random.default_rng(0)
    x = np.linspace(0, 10, 80)
    y = np.sin(2 * np.pi * x / 2.4) + 0.1 * rng.normal(size=80)  # the true period is 2.4
    out = {}
    for period in (2.4, 2.5):
        kernel = lambda a, b: periodic(a, b, period)  # noqa: E731, B023
        row = []
        for start in (10.0, 20.0, 40.0):
            ahead = np.linspace(start, start + 2.4, 49)
            mean, _ = condition(x, y, ahead, kernel, noise=0.1)
            row.append(round(np.sqrt(np.mean((mean - np.sin(2 * np.pi * ahead / 2.4)) ** 2)), 3))
        out[period] = row
    return out


if __name__ == "__main__":
    print(main())
