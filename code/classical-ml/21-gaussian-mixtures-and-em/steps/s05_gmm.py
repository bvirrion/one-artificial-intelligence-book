import numpy as np


def groups(n=500, seed=0):
    """Generated: three overlapping groups in the plane, each with its own covariance."""
    rng = np.random.default_rng(seed)
    means = np.array([[0.0, 0.0], [3.0, 3.0], [-1.0, 4.0]])
    covs = np.array([[[1.0, 0.6], [0.6, 1.0]], [[1.5, -0.5], [-0.5, 0.5]], [[0.3, 0.0], [0.0, 1.2]]])
    z = rng.choice(3, n, p=[0.5, 0.3, 0.2])
    X = np.array([rng.multivariate_normal(means[k], covs[k]) for k in z])
    return X, z


def gauss(X, mu, cov):
    """N(x | mu, cov) for every row, through the Cholesky factor cov = L L^T."""
    L = np.linalg.cholesky(cov)
    m = np.linalg.solve(L, (X - mu).T)  # whitened differences
    return np.exp(-0.5 * (m**2).sum(0)) / ((2 * np.pi) ** (X.shape[1] / 2) * np.prod(np.diag(L)))


def e_step(X, w, mu, cov):
    d = np.stack([w[k] * gauss(X, mu[k], cov[k]) for k in range(len(w))], 1)
    return d / d.sum(1, keepdims=True), float(np.log(d.sum(1)).sum())


def m_step(X, r, floor=0.0):
    nk = r.sum(0)
    mu = (r.T @ X) / nk[:, None]
    cov = np.array([((r[:, k, None] * (X - mu[k])).T @ (X - mu[k])) / nk[k] for k in range(r.shape[1])])
    return nk / len(X), mu, cov + floor * np.eye(X.shape[1])  # floor: a variance added to every diagonal


def fit(X, k, seed=0, iters=500, tol=1e-6, floor=0.0, start=None):
    rng = np.random.default_rng(seed)
    w, mu, cov = start or (np.full(k, 1 / k), X[rng.choice(len(X), k, replace=False)],
                           np.array([np.cov(X.T)] * k))
    history = []
    for _ in range(iters):
        r, ll = e_step(X, w, mu, cov)
        history.append(ll)
        if len(history) > 1 and history[-1] - history[-2] < tol:
            break
        w, mu, cov = m_step(X, r, floor)
    return (w, mu, cov), r, history


if __name__ == "__main__":
    X, z = groups()
    (w, mu, cov), r, history = fit(X, 3)
    print(f"{len(history)} iterations; log-likelihood {history[0]:.2f} -> {history[-1]:.2f}")
    order = np.argsort(mu[:, 0])
    print("weights", np.round(w[order], 3).tolist(), "means", np.round(mu[order], 2).tolist())
    print(f"points with no responsibility above 0.9: {np.mean(r.max(1) < 0.9):.3f}")
