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


def independent(R, plays=2000, runs=100, seed=0, lr=0.1, t0=16.0, decay=0.995, t_min=0.05, every=None):
    """Two independent Q-learners, each with one value per own action, many runs side by side. Each sees only its own
    action and the shared reward; the temperature falls from t0. With every, also returns A's expected target for
    each action under B's policy of the moment, every that many plays."""
    rng, rows = np.random.default_rng(seed), np.arange(runs)
    qa, qb, T, seen = np.zeros((runs, 3)), np.zeros((runs, 3)), t0, {}
    for t in range(plays + 1):
        if every and t % every == 0:
            z = np.exp((qb - qb.max(1, keepdims=True)) / T)
            seen[t] = (z / z.sum(1, keepdims=True)) @ R.T  # E over b of R[a, b], for each run and each a
        if t == plays:
            break
        a, b = boltzmann(qa, T, rng), boltzmann(qb, T, rng)
        r = R[a, b]
        qa[rows, a] += lr * (r - qa[rows, a])
        qb[rows, b] += lr * (r - qb[rows, b])
        T = max(t_min, T * decay)
    return (qa, qb, seen) if every else (qa, qb)


def outcomes(qa, qb):
    """How many runs end greedy on an optimal joint action, on the middle one, or on a mismatch."""
    a, b = qa.argmax(1), qb.argmax(1)
    best = int(((a == b) & (a != 1)).sum())
    middle = int(((a == 1) & (b == 1)).sum())
    return best, middle, len(a) - best - middle


def joint(R, plays=2000, runs=100, seed=0, lr=0.1, t0=16.0, decay=0.995, t_min=0.05):
    """A centralised learner: one value per joint action, trained on what both agents did. Each agent then plays its own
    part of the best joint action, from its own copy of the table."""
    rng, rows = np.random.default_rng(seed), np.arange(runs)
    Q, T = np.zeros((runs, 9)), t0
    for _ in range(plays):
        ab = boltzmann(Q, T, rng)  # exploration over joint actions: a = ab // 3, b = ab % 3
        Q[rows, ab] += lr * (R[ab // 3, ab % 3] - Q[rows, ab])
        T = max(t_min, T * decay)
    best = Q.argmax(1)
    return best // 3, best % 3


for k in (-30, -100):
    a, b = joint(penalty_game(k))
    best, middle = int(((a == b) & (a != 1)).sum()), int(((a == 1) & (b == 1)).sum())
    print(f"k = {k:4d}, 100 runs, one table over joint actions: optimal {best:3d}, middle {middle:3d}, "
          f"mismatched {100 - best - middle:3d}")
