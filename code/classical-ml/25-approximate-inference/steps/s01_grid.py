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


if __name__ == "__main__":
    x, y = make_data()
    p, mean, cov, log_ev = grid_truth(x, y)
    sd = np.sqrt(np.diag(cov))
    skew = (p * (W1 - mean[1]) ** 3).sum() / sd[1] ** 3
    edge = p[0].sum() + p[-1].sum() + p[:, 0].sum() + p[:, -1].sum()
    print(f"30 points, {int(y.sum())} of them 1; grid of {W0.size} weights; mass at the edge {edge:.1e}")
    print(f"posterior mean {np.round(mean, 3)}, sd {np.round(sd, 3)}, correlation {cov[0, 1] / sd[0] / sd[1]:.3f}")
    print(f"skewness of the slope {skew:.3f}; log evidence {log_ev:.4f}")
