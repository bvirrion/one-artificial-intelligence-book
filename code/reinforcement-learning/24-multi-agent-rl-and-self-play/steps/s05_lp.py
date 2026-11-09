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


for name, A in (("rock-paper-scissors", RPS), ("biased variant", BIASED)):
    p, v = solve(A)
    q, w = solve(-A.T)  # the column player's problem, as a row player of the negated, transposed game
    ap, aq = fictitious_play(A, 100_000)
    print(f"{name}: linear programme p = {np.round(p, 4)}, q = {np.round(q, 4)}, value {round(v, 10) + 0.0:+.4f}, "
          f"exploitability {exploitability(A, p, q):.4f}; fictitious play after 100,000 steps {np.round(ap[-1], 4)}")
