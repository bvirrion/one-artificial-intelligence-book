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


P, r = arrays()
gamma = 0.9
pi = np.full((25, 4), 0.25)
v, _ = evaluate(P, r, pi, gamma)
new = greedy(P, r, v, gamma)
arrows(new)
better, _ = evaluate(P, r, new, gamma)
print(f"start: {v[START]:.3f} before, {better[START]:.3f} after one improvement")
print("smallest gain over all states:", (better - v).min().round(9))

rng = np.random.default_rng(0)
worst = np.inf
for _ in range(1000):
    Pr = rng.dirichlet(np.ones(6), size=(6, 3))
    rr, pr = rng.uniform(0, 1, size=(6, 3)), rng.dirichlet(np.ones(3), size=6)
    v, _ = evaluate(Pr, rr, pr, 0.9)
    q = rr + 0.9 * Pr @ v
    v2, _ = evaluate(Pr, rr, np.eye(3)[q.argmax(axis=1)], 0.9)
    worst = min(worst, (v2 - v).min())
print(f"random problems, 1000 of them: smallest gain in any state {worst:.6f}")
