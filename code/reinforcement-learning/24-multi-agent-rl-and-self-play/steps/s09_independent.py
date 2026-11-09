import numpy as np


def penalty_game(k):
    """Claus and Boutilier's penalty game: both agents get the same reward; matching on an outer action pays 10, on the
    middle one 2, and the two outer actions mismatched pay the penalty k."""
    return np.array([[10, 0, k], [0, 2, 0], [k, 0, 10]], float)


def boltzmann(Q, T, rng):
    """One action per run, with probability proportional to exp(Q / T)."""
    z = np.exp((Q - Q.max(1, keepdims=True)) / T)
    cum = np.cumsum(z / z.sum(1, keepdims=True), 1)
    return np.minimum((rng.random((len(Q), 1)) > cum).sum(1), Q.shape[1] - 1)


def independent(R, plays=2000, runs=100, seed=0, lr=0.1, t0=16.0, decay=0.995, t_min=0.05):
    """Two independent Q-learners, each with one value per own action, many runs side by side. Each sees only its own
    action and the shared reward; the temperature falls from t0."""
    rng, rows = np.random.default_rng(seed), np.arange(runs)
    qa, qb, T = np.zeros((runs, 3)), np.zeros((runs, 3)), t0
    for _ in range(plays):
        a, b = boltzmann(qa, T, rng), boltzmann(qb, T, rng)
        r = R[a, b]
        qa[rows, a] += lr * (r - qa[rows, a])
        qb[rows, b] += lr * (r - qb[rows, b])
        T = max(t_min, T * decay)
    return qa, qb


def outcomes(qa, qb):
    """How many runs end greedy on an optimal joint action, on the middle one, or on a mismatch."""
    a, b = qa.argmax(1), qb.argmax(1)
    best = int(((a == b) & (a != 1)).sum())
    middle = int(((a == 1) & (b == 1)).sum())
    return best, middle, len(a) - best - middle


for k in (0, -30, -100):
    qa, qb = independent(penalty_game(k))
    best, middle, miss = outcomes(qa, qb)
    stuck = qa.argmax(1) == 1
    print(f"k = {k:4d}, 100 runs: optimal {best:3d}, middle {middle:3d}, mismatched {miss:3d}", end="")
    if stuck.any():
        print(f"; in those, agent A's values average {np.round(qa[stuck].mean(0), 1)}")
    else:
        print()
