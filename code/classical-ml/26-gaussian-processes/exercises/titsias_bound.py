"""Exercise 8: Titsias's bound, log N(y | 0, s^2 I + Q) - tr(K - Q) / (2 s^2), against the evidence."""
import numpy as np
from s05_noise import rbf
from s15_inducing import NOISE, make


def gauss_logpdf(C, y):
    L = np.linalg.cholesky(C)
    a = np.linalg.solve(L, y)
    return -0.5 * a @ a - np.log(np.diag(L)).sum() - 0.5 * len(y) * np.log(2 * np.pi)


def main():
    x, y = make(400)
    exact = gauss_logpdf(rbf(x, x) + NOISE**2 * np.eye(400), y)
    out = {"exact": round(exact, 2)}
    for m in (10, 20, 40, 80):
        z = np.linspace(0, 50, m)
        K_mn = rbf(z, x)
        Q = K_mn.T @ np.linalg.solve(rbf(z, z) + 1e-8 * np.eye(m), K_mn)
        trace = (400 - np.trace(Q)) / (2 * NOISE**2)  # tr(K - Q) / (2 s^2), with K's diagonal all 1
        bound = gauss_logpdf(Q + NOISE**2 * np.eye(400), y) - trace
        out[m] = (round(bound, 2), round(exact - bound, 2), round(trace, 2))
    return out


if __name__ == "__main__":
    print(main())
