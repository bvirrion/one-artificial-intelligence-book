"""Exercise 7: the gradient of the log evidence, d/d theta = tr((alpha alpha^T - K^-1) dK/d theta) / 2, checked."""
import numpy as np
from s05_noise import rbf, sample
from s08_evidence import log_evidence


def grad(x, y, length, noise):
    r2 = np.subtract.outer(x, x) ** 2
    K = rbf(x, x, length) + (noise**2 + 1e-10) * np.eye(len(x))
    Ki = np.linalg.inv(K)  # fine for 12 points; a Cholesky solve in general
    alpha = Ki @ y
    W = np.outer(alpha, alpha) - Ki
    dK_dlength = rbf(x, x, length) * r2 / length**3
    dK_dnoise = 2 * noise * np.eye(len(x))
    return 0.5 * np.sum(W * dK_dlength), 0.5 * np.sum(W * dK_dnoise)


def main():
    x, y = sample()
    out = []
    for length, noise in ((1.0, 0.3), (0.5, 0.1), (3.0, 1.0)):
        g = grad(x, y, length, noise)
        h = 1e-6
        num = ((log_evidence(x, y, length + h, noise) - log_evidence(x, y, length - h, noise)) / (2 * h),
               (log_evidence(x, y, length, noise + h) - log_evidence(x, y, length, noise - h)) / (2 * h))
        out.append((np.round(g, 4).tolist(), f"{max(abs(g[0] - num[0]), abs(g[1] - num[1])):.0e}"))
    return out


if __name__ == "__main__":
    print(main())
