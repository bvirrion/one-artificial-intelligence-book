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


def changes(P, r, gamma):
    """The largest change of each sweep of value iteration, down to 1e-8."""
    v, out = np.zeros(len(P)), []
    while not out or out[-1] >= 1e-8:
        new = (r + gamma * P @ v).max(axis=1)
        out.append(np.abs(new - v).max())
        v = new
    return out


P, r = arrays()
again = P.copy()
for s in PRIZES:
    again[s, :, START] = 1.0  # a prize no longer ends things: back to the start
print("gamma        ending: ratio  sweeps     going on: ratio  sweeps   predicted")
for gamma in (0.5, 0.9, 0.99, 0.999):
    a, b = changes(P, r, gamma), changes(again, r, gamma)
    predicted = np.log(b[0] / 1e-8) / np.log(1 / gamma)
    print(f"{gamma:5.3f} {a[-1] / a[-2]:19.4f} {len(a):7d} {b[-1] / b[-2]:19.4f} {len(b):7d} {predicted:11.0f}")
