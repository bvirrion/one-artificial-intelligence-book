import itertools

import numpy as np

GAMMA, CELLS, START = 0.9, 5, 2
states = [(cell, key) for key in (0, 1) for cell in range(CELLS)]
index = {state: i for i, state in enumerate(states)}


def arrays():
    """A corridor: the key is in cell 0, a locked door in cell 4, the start in cell 2."""
    n = len(states)
    P, r = np.zeros((n, 2, n)), np.zeros((n, 2))
    for (cell, key), s in index.items():
        if cell == CELLS - 1 and key:
            continue  # through the door: the episode has ended
        for a, move in enumerate((-1, 1)):
            to = min(max(cell + move, 0), CELLS - 1)
            P[s, a, index[(to, key or to == 0)]] = 1.0
            r[s, a] = float(key and to == CELLS - 1)
    return P, r


def value(P, r, p_right):
    """The value of a policy, given as P(right | state), from the start."""
    n = len(states)
    p = np.array(p_right)[:, None]
    P_pi = (1 - p) * P[np.arange(n), 0] + p * P[np.arange(n), 1]
    r_pi = (1 - p[:, 0]) * r[:, 0] + p[:, 0] * r[:, 1]
    return np.linalg.solve(np.eye(n) - GAMMA * P_pi, r_pi)[index[(START, False)]]


P, r = arrays()
full = max(value(P, r, c) for c in itertools.product((0.0, 1.0), repeat=len(states)))
print(f"sees the key bit, best deterministic policy:   {full:.3f}")
blind = max(value(P, r, [c[cell] for cell, _ in states])
            for c in itertools.product((0.0, 1.0), repeat=CELLS))
print(f"position only, best deterministic policy:      {blind:.3f}")
grid = np.linspace(0.0, 1.0, 21)
best, best_p = 0.0, None
for c in itertools.product(grid, repeat=3):
    p = (1.0, c[0], c[1], c[2], 0.0)
    v = value(P, r, [p[cell] for cell, _ in states])
    if v > best:
        best, best_p = v, p
print(f"position only, best random policy on the grid: {best:.3f}")
print("  P(right) in cells 0 to 4:", np.round(best_p, 2))
