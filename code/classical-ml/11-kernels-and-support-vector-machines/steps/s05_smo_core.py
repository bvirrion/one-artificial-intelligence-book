import numpy as np


def step(i, j, K, y, C, alpha, errors, b):
    """Move alpha[i] and alpha[j] together along their constraint, to the best point. Returns the new b, or None."""
    if y[i] == y[j]:
        low, high = max(0.0, alpha[i] + alpha[j] - C), min(C, alpha[i] + alpha[j])
    else:
        low, high = max(0.0, alpha[j] - alpha[i]), min(C, C + alpha[j] - alpha[i])
    curve = K[i, i] + K[j, j] - 2 * K[i, j]  # at or below zero when K is not a kernel
    if low >= high or curve <= 1e-12:
        return None
    new_j = min(high, max(low, alpha[j] + y[j] * (errors[i] - errors[j]) / curve))
    if abs(new_j - alpha[j]) < 1e-7:
        return None
    new_i = alpha[i] + y[i] * y[j] * (alpha[j] - new_j)
    di, dj = y[i] * (new_i - alpha[i]), y[j] * (new_j - alpha[j])
    b_i = b - errors[i] - di * K[i, i] - dj * K[i, j]
    b_j = b - errors[j] - di * K[i, j] - dj * K[j, j]
    new_b = b_i if 0 < new_i < C else b_j if 0 < new_j < C else (b_i + b_j) / 2
    errors += di * K[i] + dj * K[j] + (new_b - b)
    alpha[i], alpha[j] = new_i, new_j
    return new_b


def smo(K, y, C, tol=1e-3, sweeps=200, seed=0):
    """Maximise the dual two alphas at a time. Returns alpha, b, and the sweeps used, at most `sweeps`."""
    n = len(y)
    alpha, b = np.zeros(n), 0.0
    errors = -y.astype(float)
    rng = np.random.default_rng(seed)
    for sweep in range(1, sweeps + 1):
        changed = 0
        for i in rng.permutation(n):
            r = errors[i] * y[i]
            if not ((r < -tol and alpha[i] < C) or (r > tol and alpha[i] > 0)):
                continue
            for j in np.argsort(-np.abs(errors - errors[i])):  # the largest step first, and then any step at all
                moved = None if j == i else step(i, j, K, y, C, alpha, errors, b)
                if moved is not None:
                    b, changed = moved, changed + 1
                    break
        if not changed:
            return alpha, b, sweep
    return alpha, b, sweeps


def weights(alpha, y, X):
    return (alpha * y) @ X
