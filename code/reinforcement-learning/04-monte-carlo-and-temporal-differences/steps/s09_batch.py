import numpy as np

A, B = 0, 1
EPISODES = [[(A, 0.0, B), (B, 0.0, None)]] + [[(B, 1.0, None)]] * 6 + [[(B, 0.0, None)]]


def batch(update, alpha=0.01, tol=1e-9):
    """Replay the same episodes until the summed updates of a whole pass are tiny."""
    v = np.zeros(2)
    while True:
        change = np.zeros(2)
        for steps in EPISODES:
            update(steps, v, change, alpha)
        v += change
        if np.abs(change).max() < tol:
            return v


def mc_update(steps, v, change, alpha):
    g = 0.0
    for s, r, _ in reversed(steps):
        g = r + g
        change[s] += alpha * (g - v[s])


def td_update(steps, v, change, alpha):
    for s, r, to in steps:
        target = r if to is None else r + v[to]
        change[s] += alpha * (target - v[s])


print("batch Monte Carlo: V(A) = {:.4f}, V(B) = {:.4f}".format(*batch(mc_update)))
print("batch TD:          V(A) = {:.4f}, V(B) = {:.4f}".format(*batch(td_update)))
