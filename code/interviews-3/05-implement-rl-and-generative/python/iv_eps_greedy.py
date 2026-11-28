import numpy as np


def eps_greedy(q, eps, rng):
    """An action index: uniform with chance eps, else a uniformly random argmax of q."""
    q = np.asarray(q)
    if rng.random() < eps:
        return int(rng.integers(len(q)))
    best = np.flatnonzero(q == q.max())  # every tied action, not only the first
    return int(rng.choice(best))


def eps_greedy_probs(q, eps):
    """The exact probability of each action under eps_greedy."""
    q = np.asarray(q)
    best = q == q.max()
    return eps / len(q) + (1 - eps) * best / best.sum()
