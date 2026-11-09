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


P, R, start, goal = grid()
sequences, returns = paths(P, R, start, 6)
weights = np.exp(returns)  # p(O = 1 for every step | path), alpha = 1
values, counts = np.unique(returns, return_counts=True)
print(f"{len(sequences)} paths of 6 moves; returns {values.min():.0f} to {values.max():.0f}")
for value, count in zip(values[::-1][:3], counts[::-1][:3], strict=True):
    share = weights[returns == value].sum() / weights.sum()
    print(f"return {value:.0f}: {count:4d} paths, weight exp({value:.0f}) = {np.exp(value):.4f} each, "
          f"{share:.1%} of all")
