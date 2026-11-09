import numpy as np
from s02_laplace import W0, W1, grid_truth, laplace, make_data
from s03_metropolis import metropolis
from s08_vi import NODES, WEIGHTS, fit_vi


def sigmoid(a):
    return 1 / (1 + np.exp(-a))


def gaussian_predictive(mean, cov, x_new):
    """P(y = 1 | x_new) when the weights are Gaussian: the logit is Gaussian, integrated by quadrature."""
    phi = np.array([1.0, x_new])
    return sigmoid(phi @ mean + np.sqrt(phi @ cov @ phi) * NODES) @ WEIGHTS


if __name__ == "__main__":
    x, y = make_data()
    p, _, _, _ = grid_truth(x, y)
    w, cov_l, _, _ = laplace(x, y)
    m, s, _, _ = fit_vi(x, y)
    chain = metropolis(x, y, step=1.0)[0][1000:]
    print(f"x ranges over [{x.min():.2f}, {x.max():.2f}]")
    for x_new in (0.0, -3.0):
        laplace_p, vi_p = gaussian_predictive(w, cov_l, x_new), gaussian_predictive(m, np.diag(s**2), x_new)
        print(f"P(y = 1 | x = {x_new:4.1f}): grid {(p * sigmoid(W0 + x_new * W1)).sum():.4f},"
              f" Laplace {laplace_p:.4f}, VI {vi_p:.4f},"
              f" chain {sigmoid(chain @ [1.0, x_new]).mean():.4f}, MAP plugged in {sigmoid(w @ [1.0, x_new]):.4f}")
