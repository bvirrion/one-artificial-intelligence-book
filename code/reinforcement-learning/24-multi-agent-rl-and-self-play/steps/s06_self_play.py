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


def fictitious_play(A, steps):
    """Each player plays a best response to the other's empirical mixture so far. Returns the two empirical mixtures
    after every step."""
    cp, cq = np.zeros(len(A)), np.zeros(len(A[0]))
    cp[0] = cq[0] = 1  # both open with their first action
    ap, aq = [], []
    for t in range(1, steps + 1):
        ap.append(cp / t)
        aq.append(cq / t)
        i, j = (A @ cq).argmax(), (cp @ A).argmin()  # simultaneous best responses to the counts so far
        cp[i] += 1
        cq[j] += 1
    return np.array(ap), np.array(aq)


BIASED = np.array([[0, -1, 2], [1, 0, -1], [-2, 1, 0]], float)  # rock against scissors now wins or loses 2


def solve(A):
    """The row player's maximin policy and the value of the zero-sum game, by linear programming: maximise v subject to
    every column earning the row player at least v."""
    from scipy.optimize import linprog
    m, n = A.shape
    cost = np.r_[np.zeros(m), -1.0]  # linprog minimises: minimise -v
    upper = np.c_[-A.T, np.ones(n)]  # v - (p @ A)_j <= 0 for every column j
    res = linprog(cost, A_ub=upper, b_ub=np.zeros(n), A_eq=np.r_[np.ones(m), 0.0][None], b_eq=[1.0],
                  bounds=[(0, None)] * m + [(None, None)])
    return res.x[:m], res.x[m]


def win_rate(A, p, q):
    """The chance that p beats q, counting a draw as half a win."""
    return p @ (A > 0) @ q + 0.5 * p @ (A == 0) @ q


def self_play(A, generations, steps=30, lr=0.5, seed=0):
    """Each generation starts from the uniform policy and trains by policy gradient against a frozen copy of the last
    one. Returns the policies, one per generation."""
    x = np.random.default_rng(seed).normal(0, 0.5, len(A))
    policies = [softmax(x)]
    for _ in range(generations):
        frozen, x = policies[-1], np.zeros(len(A))
        for _ in range(steps):
            p = softmax(x)
            u = A @ frozen
            x = x + lr * p * (u - p @ u)
        policies.append(softmax(x))
    return policies


policies = self_play(BIASED, 9)
for g in range(1, 10):
    p = policies[g]
    past = np.mean([p @ BIASED @ q for q in policies[:g]])
    won = win_rate(BIASED, p, policies[g - 1])
    print(f"generation {g:2d}: plays {np.round(p, 3)}; wins {won:.2f} against the last, "
          f"scores {past:+.2f} against all earlier ones; exploitability {exploitability(BIASED, p, p):.2f}")
