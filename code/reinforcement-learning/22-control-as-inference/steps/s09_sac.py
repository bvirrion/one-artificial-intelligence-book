import itertools

import numpy as np

MOVES = [(-1, 0), (0, 1), (1, 0), (0, -1)]  # up, right, down, left
COLS = 5


def grid(slip=0.0):
    """Three rows of five cells. Start (1, 0), goal (1, 4); every step costs 1 until the goal, which is absorbing and
    free. Row 0 is a safe detour; a move right or left along row 1, between the ends, slips with probability slip into
    row 2, a pit that holds the agent at a cost of 1 a step. Returns P[s, a, s'], R[s, a], the start and the goal."""
    cell = lambda r, c: r * COLS + c  # noqa: E731
    P, R = np.zeros((3 * COLS, 4, 3 * COLS)), np.full((3 * COLS, 4), -1.0)
    for r, c, a in itertools.product(range(3), range(COLS), range(4)):
        s, (dr, dc) = cell(r, c), MOVES[a]
        if s == cell(1, COLS - 1):
            P[s, a, s], R[s, a] = 1.0, 0.0
        elif r == 2:
            P[s, a, s] = 1.0
        else:
            ahead = cell(min(max(r + dr, 0), 1), min(max(c + dc, 0), COLS - 1))
            risky = slip if r == 1 and 0 < c < COLS - 1 and dc != 0 else 0.0
            P[s, a, ahead] += 1 - risky
            P[s, a, cell(2, c)] += risky
    return P, R, cell(1, 0), cell(1, COLS - 1)


def paths(P, R, start, T):
    """Every sequence of T actions from start, on deterministic dynamics, with its return."""
    sequences = np.array(list(itertools.product(range(4), repeat=T)))
    returns = np.zeros(len(sequences))
    for i, actions in enumerate(sequences):
        s = start
        for a in actions:
            returns[i] += R[s, a]
            s = int(P[s, a].argmax())
    return sequences, returns


def first_move(sequences, returns, alpha=1.0):
    """p(a_0 | s_0, O): the weight exp(return / alpha) of every path, summed by its first action and normalised."""
    weights = np.exp(returns / alpha)
    return np.array([weights[sequences[:, 0] == a].sum() for a in range(4)]) / weights.sum()


def soft_vi(P, R, T, alpha=1.0, stable=True):
    """Soft value iteration for T steps, backward: Q_t = R + P V_t+1, V_t = alpha log sum_a exp(Q_t / alpha).
    Returns V_0 and the policies pi_t = exp((Q_t - V_t) / alpha), first step first."""
    V, policies = np.zeros(len(P)), []
    for _ in range(T):
        Q = R + P @ V
        top = Q.max(1) if stable else 0.0  # log sum exp(x) = m + log sum exp(x - m): nothing to overflow
        V = top + alpha * np.log(np.exp((Q - np.c_[top]) / alpha).sum(1))
        policies.append(np.exp((Q - V[:, None]) / alpha))
    return V, policies[::-1]


def logsumexp(x, axis):
    top = x.max(axis, keepdims=True)
    return (top + np.log(np.exp(x - top).sum(axis, keepdims=True))).squeeze(axis)


def inference(P, R, T, alpha=1.0):
    """Exact inference on the stochastic chain: Q_t = R + alpha log E_s' exp(V_t+1(s') / alpha), the backup of
    p(O | s, a). Returns V_0, the policies, and the posterior dynamics p(s' | s, a, O) at each step."""
    V, policies, dynamics = np.zeros(len(P)), [], []
    with np.errstate(divide="ignore"):
        log_p = np.log(P)
    for _ in range(T):
        joint = log_p + V / alpha  # log p(s' | s, a) + log p(O_t+1:T | s')
        Q = R + alpha * logsumexp(joint, 2)
        dynamics.append(np.exp(joint - logsumexp(joint, 2)[..., None]))
        V = alpha * logsumexp(Q / alpha, 1)
        policies.append(np.exp((Q - V[:, None]) / alpha))
    return V, policies[::-1], dynamics[::-1]


def evaluate(P, R, policies, start):
    """The policies' expected return from start under the true dynamics, rewards only."""
    V = np.zeros(len(P))
    for pi in policies[::-1]:
        V = (pi * (R + P @ V)).sum(1)
    return V[start]


def optimal(P, R, T):
    V = np.zeros(len(P))
    for _ in range(T):
        V = (R + P @ V).max(1)
    return V


def soft_backup_tables(P, R, T, alpha):
    """Q_t and V_t of soft value iteration with the dynamics fixed, for every step."""
    V, Qs, Vs = np.zeros(len(P)), [], [np.zeros(len(P))]
    for _ in range(T):
        Q = R + P @ V
        V = alpha * logsumexp(Q / alpha, 1)
        Qs.append(Q)
        Vs.append(V)
    return Qs[::-1], Vs[::-1]


P, R, start, goal = grid(slip=0.3)
alpha, rng = 0.3, np.random.default_rng(0)
Qs, Vs = soft_backup_tables(P, R, 10, alpha)
Q1 = Qs[1]
pi1 = np.exp((Q1 - Vs[1][:, None]) / alpha)
for s, a in ((COLS + 1, 1), (COLS + 2, 1), (1, 1), (COLS + 3, 3)):
    s2 = rng.choice(len(P), p=P[s, a])
    sac = R[s, a] + (pi1[s2] * (Q1[s2] - alpha * np.log(pi1[s2]))).sum()  # SAC: E_a' [Q - alpha log pi]
    soft = R[s, a] + alpha * logsumexp(Q1[s2] / alpha, 0)  # soft value iteration's V(s')
    print(f"s {s:2d}, a {a}, s' {s2:2d}: SAC target {sac:.6f}, soft backup {soft:.6f}")
