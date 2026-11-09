import signal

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


def evaluate(P, r, pi, gamma, tol=1e-8):
    """Iterate the backup until the largest change is below tol."""
    v, sweeps = np.zeros(len(P)), 0
    while True:
        new = backup(P, r, v, pi, gamma)
        sweeps += 1
        done = np.abs(new - v).max() < tol
        v = new
        if done:
            return v, sweeps


def on_alarm(signum, frame):
    raise TimeoutError("no answer after 2 seconds")


P, r = arrays(slip=0.0)
r[[s for s in range(25) if s not in PRIZES]] -= 0.01  # a small cost per step
circle = np.eye(4)[np.full(25, UP)]
circle[[20, 21, 16, 15]] = np.eye(4)[[RIGHT, UP, LEFT, DOWN]]
print("gamma 0.99:", evaluate(P, r, circle, 0.99)[0][START].round(3))
signal.signal(signal.SIGALRM, on_alarm)
signal.alarm(2)
try:
    print("gamma 1:", evaluate(P, r, circle, 1.0)[0][START].round(3))
except TimeoutError as stopped:
    print("gamma 1:", stopped)
