"""Exercise 6: Valiant's learner as the number of variables grows: measured need against the bound."""
import numpy as np

P, K = 0.8, 4  # each variable 1 with probability 0.8; the target is the first K variables


def failure(n, m, eps, rng, runs):
    X = rng.random((runs, m, n)) < P
    y = X[:, :, :K].all(2)
    keep = np.where(y[:, :, None], X, True).all(1)  # a variable survives if it is 1 in every positive
    extra = keep[:, K:].sum(1)
    return np.mean(P**K * (1 - P**extra) > eps)


def need(n, eps=0.1, delta=0.05, runs=4000, seed=0):
    rng = np.random.default_rng(seed)
    m = 1
    while failure(n, m, eps, rng, runs) > delta:
        m += 1
    return m


def bound(n, eps=0.1, delta=0.05):
    return int(np.ceil((n * np.log(2) + np.log(1 / delta)) / eps))


if __name__ == "__main__":
    for n in (10, 20, 40, 80):
        print(n, need(n), bound(n))
