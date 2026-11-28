import numpy as np


def lasso_cd(X, y, alpha, sweeps=10_000, tol=1e-12):
    """Minimise (1/2n)|y - X w|^2 + alpha |w|_1 one coordinate at a time."""
    n, d = X.shape
    w = np.zeros(d)
    r = y.astype(float).copy()  # residual y - X w, kept up to date
    col = (X * X).sum(0) / n
    sweep = 0
    while sweep < sweeps:
        sweep += 1
        biggest = 0.0
        for j in np.flatnonzero(col > 0):
            rho = X[:, j] @ r / n + col[j] * w[j]  # fit of column j without itself
            new = np.sign(rho) * max(abs(rho) - alpha, 0.0) / col[j]  # soft threshold
            if new != w[j]:
                r -= X[:, j] * (new - w[j])
                biggest = max(biggest, abs(new - w[j]))
                w[j] = new
        if biggest < tol:
            break
    return w, sweep
