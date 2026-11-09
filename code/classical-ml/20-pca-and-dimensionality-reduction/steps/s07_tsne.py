import numpy as np
from sklearn.datasets import load_digits


def affinities(X, perplexity=30.0, steps=60):
    """p(j|i) with a Gaussian whose width is searched, per row, until 2**entropy equals the perplexity."""
    d2 = ((X[:, None] - X[None]) ** 2).sum(-1)
    n, target = len(X), np.log(perplexity)
    P = np.zeros((n, n))
    for i in range(n):
        lo, hi, beta = 0.0, np.inf, 1.0  # beta = 1 / (2 sigma^2)
        others = np.arange(n) != i
        for _ in range(steps):  # bisection on beta
            p = np.exp(-(d2[i, others] - d2[i, others].min()) * beta)
            p /= p.sum()
            entropy = -(p * np.log(p + 1e-300)).sum()
            if entropy > target:
                lo, beta = beta, beta * 2 if hi == np.inf else (beta + hi) / 2
            else:
                hi, beta = beta, (lo + beta) / 2
        P[i, others] = p
    return (P + P.T) / (2 * n)  # symmetric, sums to 1


def kl(P, Y):
    W = 1 / (1 + ((Y[:, None] - Y[None]) ** 2).sum(-1))
    np.fill_diagonal(W, 0)
    Q = W / W.sum()
    mask = P > 0
    return float((P[mask] * np.log(P[mask] / Q[mask])).sum()), Q, W


def tsne(X, perplexity=30.0, iters=500, rate=100.0, seed=0, report=()):
    """Exact gradient: 4 sum_j (p_ij - q_ij) (y_i - y_j) / (1 + |y_i - y_j|^2); early exaggeration for 100 steps."""
    P = affinities(X, perplexity)
    Y = np.random.default_rng(seed).normal(0, 1e-4, (len(X), 2))
    velocity = np.zeros_like(Y)
    for t in range(iters):
        exaggeration, momentum = (12.0, 0.5) if t < 100 else (1.0, 0.8)
        cost, Q, W = kl(P, Y)
        if t in report:
            print(f"iteration {t:3d}: KL(P || Q) {cost:.4f}")
        M = (exaggeration * P - Q) * W
        grad = 4 * (M.sum(1)[:, None] * Y - M @ Y)
        velocity = momentum * velocity - rate * grad
        Y = Y + velocity
    return Y, kl(P, Y)[0]


if __name__ == "__main__":
    X, y = load_digits(return_X_y=True)
    X, y = X[:300], y[:300]
    Y, cost = tsne(X, report=(0, 100, 200, 499))
    nearest = ((Y[:, None] - Y[None]) ** 2).sum(-1)
    np.fill_diagonal(nearest, np.inf)
    print(f"final KL {cost:.4f}; nearest neighbour in the picture has the same digit for"
          f" {np.mean(y[nearest.argmin(1)] == y):.3f} of the points")
