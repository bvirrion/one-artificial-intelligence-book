import numpy as np

N, TARGET, P = 20, [2, 5, 11, 17], 0.8  # 20 yes-no variables, each 1 w.p. 0.8; target: x2 and x5 and x11 and x17


def learn(X, y):
    """The elimination learner for monotone conjunctions: start with every variable, and strike out each variable
    that is 0 in some positive example. Negative examples are never used."""
    keep = np.ones(N, bool)
    for row in X[y == 1]:
        keep &= row.astype(bool)
    return np.flatnonzero(keep)


def true_error(kept):
    """Exact: the learnt rule holds the target's variables and maybe extra ones; it errs exactly on the
    positives where an extra variable is 0."""
    extra = len(set(kept) - set(TARGET))
    return P ** len(TARGET) * (1 - P**extra)


def failure_rate(m, eps, rng, runs=20000):
    errors = np.empty(runs)
    for r in range(runs):
        X = (rng.random((m, N)) < P).astype(int)
        errors[r] = true_error(learn(X, X[:, TARGET].all(1)))
    return np.mean(errors > eps)


if __name__ == "__main__":
    eps, delta = 0.1, 0.05
    m = int(np.ceil((N * np.log(2) + np.log(1 / delta)) / eps))  # |H| = 2^20 monotone conjunctions
    rng = np.random.default_rng(0)
    print(f"finite-class bound with |H| = 2^{N}: m = {m}")
    for size in (10, 20, 30, 40, 60, m):
        print(f"m = {size:3d}: failure rate over 20000 runs {failure_rate(size, eps, rng):.5f}")
