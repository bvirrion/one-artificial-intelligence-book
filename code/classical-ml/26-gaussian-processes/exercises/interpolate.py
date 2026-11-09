"""Exercise 3: the noisy points of s05, conditioned as if exact (jitter only) and with the noise."""
import numpy as np
from s05_noise import condition, rbf, sample


def main():
    x, y = sample()
    grid = np.linspace(0, 10, 401)
    out = {}
    for name, noise in (("exact", 0.0), ("noise 0.3", 0.3)):
        mean, _ = condition(x, y, grid, rbf, noise=noise)
        out[name] = (round(np.sqrt(np.mean((mean - np.sin(grid)) ** 2)), 3), round(np.abs(mean).max(), 3))
    return out


if __name__ == "__main__":
    print(main())
