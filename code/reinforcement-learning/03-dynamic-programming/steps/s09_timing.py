import time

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


def greedy(P, r, v, gamma):
    """The action that looks best after one step, as a one-hot table."""
    q = r + gamma * P @ v
    return np.eye(4)[q.argmax(axis=1)]


def arrows(pi):
    marks = {s: "*" for s in PRIZES}
    for row in range(SIZE):
        print(" ".join(marks.get(row * SIZE + col, "^>v<"[pi[row * SIZE + col].argmax()]) for col in range(SIZE)))


def policy_iteration(P, r, gamma):
    """Evaluate, improve, and stop when the policy no longer changes."""
    pi, rounds, total = np.eye(4)[np.zeros(len(P), dtype=int)], 0, 0
    while True:
        v, sweeps = evaluate(P, r, pi, gamma)
        new = greedy(P, r, v, gamma)
        rounds, total = rounds + 1, total + sweeps
        if (new == pi).all():
            return pi, v, rounds, total
        pi = new


def value_iteration(P, r, gamma, tol=1e-8):
    """Replace the average over the policy by a max."""
    v, sweeps = np.zeros(len(P)), 0
    while True:
        new = (r + gamma * P @ v).max(axis=1)
        sweeps += 1
        done = np.abs(new - v).max() < tol
        v = new
        if done:
            return v, sweeps


print("laptop, one thread; gamma 0.99, slip 0.1")
print(" side  states  PI rounds  PI sweeps  PI seconds  VI sweeps  VI seconds")
for side in (5, 10, 15, 20):
    P, r = arrays(0.1, side, {side * 2: 5.0, side - 1: 7.0})
    t0 = time.perf_counter()
    _, _, rounds, total = policy_iteration(P, r, 0.99)
    t1 = time.perf_counter()
    _, sweeps = value_iteration(P, r, 0.99)
    t2 = time.perf_counter()
    print(f"{side:5d} {side**2:7d} {rounds:10d} {total:10d} {t1 - t0:11.2f} {sweeps:10d} {t2 - t1:11.2f}")
