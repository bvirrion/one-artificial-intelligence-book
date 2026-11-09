import numpy as np
from s02_laplace import CELL, PRIOR_SD, W0, W1, grid_truth, make_data
from scipy.optimize import minimize

NODES, WEIGHTS = np.polynomial.hermite_e.hermegauss(40)  # E[f(z)], z ~ N(0, 1), as a sum of 40 terms
WEIGHTS = WEIGHTS / WEIGHTS.sum()


def elbo(params, x, y):
    """E_q[log p(y | w)] + E_q[log p(w)] + entropy of q, for q = N(m0, s0^2) N(m1, s1^2)."""
    m0, m1, s0, s1 = params[0], params[1], np.exp(params[2]), np.exp(params[3])
    mu, sd = m0 + m1 * x, np.sqrt(s0**2 + s1**2 * x**2)  # each logit a = w0 + w1 x is Gaussian under q
    a = mu[:, None] + sd[:, None] * NODES  # quadrature points for every data point
    expected_loglik = (y * mu).sum() - (np.logaddexp(0, a) @ WEIGHTS).sum()
    expected_logprior = -(m0**2 + s0**2 + m1**2 + s1**2) / (2 * PRIOR_SD**2) - np.log(2 * np.pi * PRIOR_SD**2)
    entropy = np.log(2 * np.pi * np.e * s0 * s1)
    return expected_loglik + expected_logprior + entropy


def fit_vi(x, y, start=(0.0, 0.0, 0.0, 0.0)):
    result = minimize(lambda v: -elbo(v, x, y), np.array(start), method="L-BFGS-B")
    return result.x[:2], np.exp(result.x[2:]), -result.fun, result.nfev


if __name__ == "__main__":
    x, y = make_data()
    p, mean, cov, log_ev = grid_truth(x, y)
    m, s, bound, nfev = fit_vi(x, y)
    print(f"VI  : mean {np.round(m, 3)}, sd {np.round(s, 3)}, ELBO {bound:.4f}; {nfev} evaluations of the ELBO")
    print(f"grid: mean {np.round(mean, 3)}, sd {np.round(np.sqrt(np.diag(cov)), 3)}, log evidence {log_ev:.4f}")
    q = np.exp(-((W0 - m[0]) / s[0]) ** 2 / 2 - ((W1 - m[1]) / s[1]) ** 2 / 2) / (2 * np.pi * s[0] * s[1]) * CELL
    kl = (q * (np.log(q) - np.log(p))).sum()  # KL(q || posterior), summed on the grid
    print(f"gap {log_ev - bound:.4f}; KL(q || posterior) on the grid {kl:.4f}")
    print(f"sd ratio VI / grid {np.round(s / np.sqrt(np.diag(cov)), 3)}; sqrt(1 - rho^2) for the grid's rho"
          f" {np.sqrt(1 - cov[0, 1] ** 2 / cov[0, 0] / cov[1, 1]):.3f}")
