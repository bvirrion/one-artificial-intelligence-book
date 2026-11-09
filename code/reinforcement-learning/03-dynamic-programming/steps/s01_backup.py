import numpy as np

UP, RIGHT, DOWN, LEFT = 0, 1, 2, 3
MOVES = [(-1, 0), (0, 1), (1, 0), (0, -1)]
SIZE, START = 5, 20
PRIZES = {10: 5.0, 4: 7.0}


def arrays(slip=0.1, size=SIZE, prizes=None):
    """The model of chapter 2: P[s, a, s'] and r[s, a]. A prize state has no outgoing arrows."""
    prizes = PRIZES if prizes is None else prizes
    n = size * size
    P, r = np.zeros((n, 4, n)), np.zeros((n, 4))
    for s in range(n):
        if s in prizes:
            continue
        row, col = divmod(s, size)
        for a in range(4):
            for b in range(4):
                to_row = min(max(row + MOVES[b][0], 0), size - 1)
                to_col = min(max(col + MOVES[b][1], 0), size - 1)
                to = to_row * size + to_col
                chance = slip / 4 + (1 - slip) * (a == b)
                P[s, a, to] += chance
                r[s, a] += chance * prizes.get(to, 0.0)
    return P, r


def show(v):
    for row in v.reshape(SIZE, SIZE):
        print(" ".join(f"{x:6.3f}" for x in row))


def backup(P, r, v, pi, gamma):
    """One sweep: V(s) <- sum over a of pi(a|s) [r(s, a) + gamma sum over s' of P(s'|s, a) V(s')]."""
    return (pi * (r + gamma * P @ v)).sum(axis=1)


P, r = arrays()
gamma = 0.9
pi = np.full((25, 4), 0.25)  # the uniform random policy
v = backup(P, r, np.zeros(25), pi, gamma)
print("after one sweep:")
show(v)
print("square 15:", v[15], "= 0.25 * 0.025 * 5 * 3 + 0.25 * 0.925 * 5")
