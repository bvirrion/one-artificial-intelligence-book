import numpy as np

RPS = np.array([[0, -1, 1], [1, 0, -1], [-1, 1, 0]], float)  # the row player's payoff; the column player gets minus it
NAMES = ("rock", "paper", "scissors")


def best_response(A, q):
    """The row player's best pure action against the column player's policy q, and what it earns."""
    values = A @ q
    return int(values.argmax()), values.max()


def exploitability(A, p, q):
    """What two best responders gain: the row player's best against q plus the column player's best against p. Zero
    exactly when (p, q) is an equilibrium of the zero-sum game A."""
    return (A @ q).max() - (p @ A).min()


def softmax(x):
    e = np.exp(x - x.max())
    return e / e.sum()


def play(A, steps, lr=0.1, seed=0):
    """Both players follow the exact policy gradient of their own expected payoff, at the same time, from random
    logits. Returns the policies at every step."""
    rng = np.random.default_rng(seed)
    x, y = rng.normal(0, 0.5, 3), rng.normal(0, 0.5, 3)
    ps, qs = [], []
    for _ in range(steps):
        p, q = softmax(x), softmax(y)
        ps.append(p)
        qs.append(q)
        u, w = A @ q, -(p @ A)  # each action's payoff for the row player, and for the column player
        x, y = x + lr * p * (u - p @ u), y + lr * q * (w - q @ w)  # the softmax policy gradient of p @ A @ q
    return np.array(ps), np.array(qs)


def running_mean(xs):
    """The average of the first t + 1 policies, for every t."""
    return np.cumsum(xs, 0) / np.arange(1, len(xs) + 1)[:, None]


ps, qs = play(RPS, 100_001)
ap, aq = running_mean(ps), running_mean(qs)
for t in (100, 1_000, 10_000, 30_000, 100_000):
    print(f"step {t:7,d}: exploitability of the last policies {exploitability(RPS, ps[t], qs[t]):.3f}, "
          f"of the averages {exploitability(RPS, ap[t], aq[t]):.4f}; average row policy {np.round(ap[t], 3)}")
