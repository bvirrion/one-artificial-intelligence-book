import numpy as np
from s05_noise import condition, rbf
from scipy.optimize import minimize


def log_evidence(x, y, length, noise, scale=1.0):
    """log N(y | 0, K + noise^2 I), through a Cholesky factor."""
    L = np.linalg.cholesky(rbf(x, x, length, scale) + (noise**2 + 1e-10) * np.eye(len(x)))
    alpha = np.linalg.solve(L.T, np.linalg.solve(L, y))
    return -0.5 * y @ alpha - np.log(np.diag(L)).sum() - 0.5 * len(x) * np.log(2 * np.pi)


def fit(x, y, start):
    """L-BFGS on log length-scale and log noise, from a start."""
    bounds = [(np.log(0.05), np.log(100.0)), (np.log(1e-3), np.log(10.0))]  # keeps the search where K is finite
    result = minimize(lambda v: -log_evidence(x, y, *np.exp(v)), np.log(start), method="L-BFGS-B", bounds=bounds)
    return np.exp(result.x), -result.fun


if __name__ == "__main__":
    rng = np.random.default_rng(13)
    x = np.sort(rng.uniform(-5, 5, 7))  # generated: 7 draws of a GP with length-scale 1 and noise sd 0.1
    K = rbf(x, x) + 0.01 * np.eye(7)
    y = np.linalg.cholesky(K) @ rng.normal(size=7)
    lengths = np.exp(np.linspace(np.log(0.1), np.log(100), 121))
    noises = np.exp(np.linspace(np.log(0.003), np.log(3), 121))
    E = np.array([[log_evidence(x, y, ell, s) for ell in lengths] for s in noises])
    peaks = [(i, j) for i in range(1, 120) for j in range(1, 120) if E[i, j] == E[i - 1:i + 2, j - 1:j + 2].max()]
    for i, j in peaks:
        print(f"grid peak: length-scale {lengths[j]:.2f}, noise sd {noises[i]:.3f}, log evidence {E[i, j]:.3f}")
    for start in ((0.5, 0.05), (5.0, 1.0)):
        (ell, s), ev = fit(x, y, start)
        mean, cov = condition(x, y, np.linspace(-5, 5, 101), lambda a, b: rbf(a, b, ell), noise=s)  # noqa: B023
        print(f"L-BFGS from {start}: length-scale {ell:.2f}, noise sd {s:.3f}, log evidence {ev:.3f};"
              f" the mean spans {np.ptp(mean):.2f}, the data {np.ptp(y):.2f}")
