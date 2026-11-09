import numpy as np
from s05_noise import condition, rbf, sample

if __name__ == "__main__":
    x, y = sample()
    grid = np.linspace(0, 10, 401)
    for length in (0.1, 1.0, 10.0):
        mean, cov = condition(x, y, grid, lambda a, b: rbf(a, b, length), noise=0.3)  # noqa: B023
        sd = np.sqrt(np.clip(np.diag(cov), 0, None))
        inside = np.mean(np.abs(np.sin(grid) - mean) <= 1.6449 * sd)
        print(f"length-scale {length:4.1f}: error of the mean {np.sqrt(np.mean((mean - np.sin(grid)) ** 2)):.3f},"
              f" band half-width {1.6449 * sd.mean():.2f} on average, holds sin(x) at {inside:.2f} of the grid")
