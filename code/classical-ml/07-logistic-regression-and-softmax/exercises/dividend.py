"""The weekend problem: Hessian conditioning and steps to a target, column by column."""
import warnings

import common  # noqa: F401
import numpy as np
from s01_blobs import blobs
from s02_loss import log_loss
from s03_gradient import gradient
from scipy.optimize import minimize


def hessian(X, w, b):
    """Of the log-loss at (w, b), with the intercept as a last coordinate."""
    full = np.column_stack([X, np.ones(len(X))])
    p = 1 / (1 + np.exp(-(X @ w + b)))
    return (full.T * (p * (1 - p))) @ full / len(X)


def optimum(X, y):
    def f(v):
        return log_loss(v[:-1], v[-1], X, y)

    def g(v):
        a, c = gradient(v[:-1], v[-1], X, y)
        return np.r_[a, c]

    return minimize(f, np.zeros(X.shape[1] + 1), jac=g, method="BFGS", options={"gtol": 1e-8}).x


def steps_to(X, y, gap, limit=1000000):
    """Gradient descent at rate 1 / L, where L is the largest eigenvalue of the Hessian at zero."""
    best = optimum(X, y)
    target = log_loss(best[:-1], best[-1], X, y) + gap
    rate = 1 / np.linalg.eigvalsh(hessian(X, np.zeros(X.shape[1]), 0.0)).max()
    w, b = np.zeros(X.shape[1]), 0.0
    for step in range(1, limit + 1):
        a, c = gradient(w, b, X, y)
        w, b = w - rate * a, b - rate * c
        if log_loss(w, b, X, y) < target:
            return step
    return None


def row(scale):
    X, y = blobs(n=400, seed=2)
    X = X + np.array([3.0, 0.0])  # planted: the cloud does not sit at the origin
    X = X * np.array([scale, 1.0])
    best = optimum(X, y)
    kappa = np.linalg.cond(hessian(X, best[:-1], best[-1]))
    return kappa, steps_to(X, y, 1e-3)


def standardised(scale):
    X, y = blobs(n=400, seed=2)
    X = X + np.array([3.0, 0.0])
    X = X * np.array([scale, 1.0])
    X = (X - X.mean(axis=0)) / X.std(axis=0)
    best = optimum(X, y)
    return np.linalg.cond(hessian(X, best[:-1], best[-1])), steps_to(X, y, 1e-3)


def extras():
    warnings.simplefilter("ignore")
    X, y = blobs(n=400, seed=2)
    X = (X + np.array([3.0, 0.0])) * np.array([20.0, 1.0])
    best = optimum(X, y)
    at_zero = np.linalg.eigvalsh(hessian(X, np.zeros(2), 0.0)).max()
    at_best = np.linalg.eigvalsh(hessian(X, best[:-1], best[-1])).max()
    start = log_loss(np.zeros(2), 0.0, X, y) - log_loss(best[:-1], best[-1], X, y)
    Z, y = blobs(n=400, seed=2)
    Z = Z * np.array([20.0, 1.0])
    best_z = optimum(Z, y)
    no_shift = (np.linalg.cond(hessian(Z, best_z[:-1], best_z[-1])), steps_to(Z, y, 1e-3))
    S = (X - X.mean(axis=0)) / X.std(axis=0)
    twist = np.column_stack([S[:, 0], 0.995 * S[:, 0] + 0.1 * S[:, 1]])
    best_t = optimum(twist, y)
    return {"L ratio": float(at_zero / at_best), "start gap": float(start), "no shift": no_shift,
            "kappa correlated": float(np.linalg.cond(hessian(twist, best_t[:-1], best_t[-1]))),
            "correlation": float(np.corrcoef(twist.T)[0, 1]), "kappa standardised": float(np.linalg.cond(
                hessian(S, *_split(optimum(S, y)))))}


def _split(v):
    return v[:-1], v[-1]


def main(scales=(1.0, 2.0, 3.0, 5.0, 10.0, 20.0)):
    warnings.simplefilter("ignore")
    return [(s, *row(s)) for s in scales], standardised(scales[-1])


if __name__ == "__main__":
    rows, std = main()
    print("scale      kappa    steps  steps / kappa")
    for s, kappa, steps in rows:
        print(f"{s:5.0f} {kappa:10.0f} {steps:8d} {steps / kappa:10.4f}")
    print(f"standardised: kappa {std[0]:.0f}, steps {std[1]}")
    print(f"ratio of steps, largest scale to standardised: {rows[-1][2] / std[1]:.0f}", end="")
    print(f"; of kappa: {rows[-1][1] / std[0]:.0f}")
    print("extras", extras())
