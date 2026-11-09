"""Fit one Gaussian to two peaks, by each direction of KL."""
import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm

x = np.linspace(-8, 8, 4_001)
dx = x[1] - x[0]
p = 0.5 * norm.pdf(x, -2, 0.6) + 0.5 * norm.pdf(x, 2, 0.6)


def kl_on_grid(a, b):
    """KL(a || b) in nats, integrated on the grid."""
    keep = a > 1e-300
    return np.sum(a[keep] * np.log(a[keep] / np.maximum(b[keep], 1e-300))) * dx


def fit(direction, start):
    def objective(theta):
        q = norm.pdf(x, theta[0], np.exp(theta[1]))
        return kl_on_grid(p, q) if direction == "forward" else kl_on_grid(q, p)
    theta = minimize(objective, start, method="Nelder-Mead", options={"xatol": 1e-6, "fatol": 1e-10}).x
    return theta[0], np.exp(theta[1]), objective(theta)


if __name__ == "__main__":
    for direction in ("forward", "reverse"):
        mu, sigma, value = fit(direction, [0.5, 0.0])
        print(f"{direction}: mean {round(mu, 4) + 0.0:7.4f}   sd {sigma:.4f}   KL {value:.4f} nats")
    print(f"mixture: mean 0, sd {np.sqrt(0.6 ** 2 + 2 ** 2):.4f}")
