"""Exercise 1: one weight, three points, prior N(0, 4): Newton to the mode, the Laplace sd, the grid's answer."""
import numpy as np

X, Y, PRIOR_VAR = np.array([-1.0, 0.5, 2.0]), np.array([0.0, 1.0, 1.0]), 4.0


def log_joint(w):
    a = np.multiply.outer(w, X)
    return (Y * a - np.logaddexp(0, a)).sum(-1) - w**2 / (2 * PRIOR_VAR)


def main():
    w, steps = 0.0, []
    for _ in range(4):
        p = 1 / (1 + np.exp(-w * X))
        grad, h = X @ (Y - p) - w / PRIOR_VAR, (X**2 * p * (1 - p)).sum() + 1 / PRIOR_VAR
        w = w + grad / h
        steps.append(round(w, 4))
    p = 1 / (1 + np.exp(-w * X))
    h = (X**2 * p * (1 - p)).sum() + 1 / PRIOR_VAR
    grid = np.linspace(-10, 15, 250001)
    dens = np.exp(log_joint(grid) - log_joint(grid).max())
    dens /= dens.sum()
    mean = (dens * grid).sum()
    return steps, round(1 / np.sqrt(h), 4), round(mean, 4), round(np.sqrt((dens * (grid - mean) ** 2).sum()), 4)


if __name__ == "__main__":
    print(main())
