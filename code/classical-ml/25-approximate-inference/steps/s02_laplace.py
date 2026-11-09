import numpy as np

PRIOR_SD = 2.0  # each weight is N(0, 4) a priori
W0, W1 = np.meshgrid(np.linspace(-4, 6, 401), np.linspace(-3, 9, 481))  # intercept across, slope down
CELL = (W0[0, 1] - W0[0, 0]) * (W1[1, 0] - W1[0, 0])


def make_data(n=30, seed=0, w=(0.5, 2.0)):
    """Generated: x standard normal, y = 1 with probability sigmoid(w0 + w1 x)."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    return x, (rng.random(n) < 1 / (1 + np.exp(-(w[0] + w[1] * x)))).astype(float)


def log_joint(w0, w1, x, y):
    """log p(y | w) + log p(w), for arrays of weights of any shape."""
    a = np.multiply.outer(w0, np.ones_like(x)) + np.multiply.outer(w1, x)
    loglik = (y * a - np.logaddexp(0, a)).sum(-1)  # Bernoulli with a logit: y a - log(1 + e^a)
    return loglik - (w0**2 + w1**2) / (2 * PRIOR_SD**2) - np.log(2 * np.pi * PRIOR_SD**2)


def grid_truth(x, y):
    """The posterior on the grid, its moments, and the log evidence: the answers every method is held to."""
    lj = log_joint(W0, W1, x, y)
    top = lj.max()
    log_ev = top + np.log(np.exp(lj - top).sum() * CELL)
    p = np.exp(lj - log_ev) * CELL
    mean = np.array([(p * W0).sum(), (p * W1).sum()])
    cov = np.cov(np.stack([W0.ravel(), W1.ravel()]), aweights=p.ravel(), bias=True)
    return p, mean, cov, log_ev


def laplace(x, y, steps=20):
    """Newton's method to the MAP; the Gaussian with the curvature there; the evidence that Gaussian implies."""
    X, w = np.column_stack([np.ones_like(x), x]), np.zeros(2)
    for _ in range(steps):
        p = 1 / (1 + np.exp(-X @ w))
        grad = X.T @ (y - p) - w / PRIOR_SD**2
        H = X.T @ (X * (p * (1 - p))[:, None]) + np.eye(2) / PRIOR_SD**2  # minus the Hessian of the log joint
        w = w + np.linalg.solve(H, grad)
    log_ev = log_joint(w[0], w[1], x, y) + np.log(2 * np.pi) - 0.5 * np.log(np.linalg.det(H))
    return w, np.linalg.inv(H), log_ev, H


if __name__ == "__main__":
    x, y = make_data()
    p, mean, cov, log_ev = grid_truth(x, y)
    sd = np.sqrt(np.diag(cov))
    skew = (p * (W1 - mean[1]) ** 3).sum() / sd[1] ** 3
    edge = p[0].sum() + p[-1].sum() + p[:, 0].sum() + p[:, -1].sum()
    print(f"30 points, {int(y.sum())} of them 1; grid of {W0.size} weights; mass at the edge {edge:.1e}")
    print(f"posterior mean {np.round(mean, 3)}, sd {np.round(sd, 3)}, correlation {cov[0, 1] / sd[0] / sd[1]:.3f}")
    print(f"skewness of the slope {skew:.3f}; log evidence {log_ev:.4f}")
    w, cov_l, ev_l, H = laplace(x, y)
    f, e = lambda v: log_joint(v[0], v[1], x, y), np.eye(2) * 1e-4  # central differences, step 1e-4
    numeric = -np.array([[(f(w + a + b) - f(w + a - b) - f(w - a + b) + f(w - a - b)) / 4e-8 for b in e] for a in e])
    print(f"Laplace: mode {np.round(w, 3)}, sd {np.round(np.sqrt(np.diag(cov_l)), 3)}, log evidence {ev_l:.4f};"
          f" Hessian against differences {np.abs(H - numeric).max():.1e}")
