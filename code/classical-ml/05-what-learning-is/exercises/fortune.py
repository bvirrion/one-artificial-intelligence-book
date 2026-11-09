"""The weekend problem: the best of M random predictors on n coin flips."""
import math

import common  # noqa: F401
import numpy as np


def best_of(m, n, rng, repeats=2000):
    """Each predictor's score is a binomial, independently of the others when guesses are independent."""
    if m <= 100:
        return float(np.mean(rng.binomial(n, 0.5, (repeats, m)).max(axis=1) / n))
    return float(np.mean([rng.binomial(n, 0.5, m).max() / n for _ in range(200)]))


def formula(m, n):
    return math.sqrt(math.log(m) / (2 * n))


def exceed(k, n):
    """P(score >= k / n) for one predictor, exactly."""
    return sum(math.comb(n, i) for i in range(k, n + 1)) / 2**n


def table():
    rng = np.random.default_rng(17)
    rows = []
    for n in (100, 1000, 10000):
        for m in (10, 100, 1000, 10000):
            inflation = best_of(m, n, rng) - 0.5
            rows.append((n, m, inflation, formula(m, n), inflation / formula(m, n)))
    return rows


def correlated(m=1000, n=100, repeats=200, shared=0.9):
    """Predictors that copy one parent on most points: the same M, less inflation."""
    rng = np.random.default_rng(18)
    out = []
    for _ in range(repeats):
        labels = rng.integers(0, 2, n)
        parent = rng.integers(0, 2, n)
        copy = rng.random((m, n)) < shared
        guesses = np.where(copy, parent, rng.integers(0, 2, (m, n)))
        out.append((guesses == labels).mean(axis=1).max())
    return float(np.mean(out))


def adaptive(n=1000, features=1000, keep=50, repeats=100):
    """Keep the features that agree most with noise, vote them, score on the same points, then on fresh ones."""
    rng = np.random.default_rng(19)
    same, fresh = [], []
    for _ in range(repeats):
        labels = rng.choice([-1, 1], n)
        columns = rng.choice([-1, 1], (n, features))
        agreement = columns.T @ labels
        chosen = np.argsort(agreement)[-keep:]
        vote = np.sign(columns[:, chosen].sum(axis=1) + 0.5)
        same.append(np.mean(vote == labels))
        fresh_labels = rng.choice([-1, 1], n)
        fresh_vote = np.sign(rng.choice([-1, 1], (n, keep)).sum(axis=1) + 0.5)
        fresh.append(np.mean(fresh_vote == fresh_labels))
    return float(np.mean(same)), float(np.mean(fresh))


if __name__ == "__main__":
    print("     n      M  inflation  formula  ratio")
    for n, m, inflation, f, ratio in table():
        print(f"{n:6d} {m:6d} {inflation:10.4f} {f:8.4f} {ratio:6.3f}")
    print(f"exact P(score >= 0.65) on 100 flips: {exceed(65, 100):.6f}")
    print(f"M at which one such score is expected: {1 / exceed(65, 100):.0f}")
    print(f"correlated, 1000 predictors: {correlated():.3f}")
    same, fresh = adaptive()
    print(f"adaptive vote on the same points {same:.3f}, on fresh points {fresh:.3f}")
    print(f"n for inflation 0.01 at M=10000: {math.log(10000) / (2 * 0.01**2):.0f}")
