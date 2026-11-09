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


ps, qs = play(RPS, 100_001)
for t in (0, 1_000, 10_000, 30_000, 100_000):
    print(f"step {t:7,d}: row plays {np.round(ps[t], 3)}, column {np.round(qs[t], 3)}, "
          f"exploitability {exploitability(RPS, ps[t], qs[t]):.3f}")
