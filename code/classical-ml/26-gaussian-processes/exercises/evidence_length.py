"""Exercise 4: on s05's points, the length-scale the evidence picks against the one closest to the truth."""
import numpy as np
from s05_noise import condition, rbf, sample
from s08_evidence import log_evidence


def main():
    x, y = sample()
    grid = np.linspace(0, 10, 401)
    lengths = np.exp(np.linspace(np.log(0.1), np.log(10), 81))
    ev = [log_evidence(x, y, ell, 0.3) for ell in lengths]
    err = [np.sqrt(np.mean((condition(x, y, grid, lambda a, b: rbf(a, b, ell), noise=0.3)[0]  # noqa: B023
                            - np.sin(grid)) ** 2)) for ell in lengths]
    i, j = int(np.argmax(ev)), int(np.argmin(err))
    return round(lengths[i], 3), round(err[i], 3), round(lengths[j], 3), round(err[j], 3)


if __name__ == "__main__":
    print(main())
