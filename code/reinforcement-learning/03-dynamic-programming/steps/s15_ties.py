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


def greedy(P, r, v, gamma, rng):
    """Any best action, chosen at random among ties."""
    q = r + gamma * P @ v
    best = np.isclose(q, q.max(axis=1, keepdims=True))
    return np.eye(4)[[rng.choice(np.flatnonzero(row)) for row in best]]


def keep_if_tied(P, r, v, gamma, pi):
    """Change a state's action only if another is strictly better."""
    q = r + gamma * P @ v
    new = np.eye(4)[q.argmax(axis=1)]
    tied = np.isclose((pi * q).sum(axis=1), q.max(axis=1))
    new[tied] = pi[tied]
    return new


P, r = arrays(slip=0.0)
gamma = 0.9
print("seed   rounds, random among ties   rounds, keep the action if tied")
for seed in range(5):
    rng = np.random.default_rng(seed)
    pi, rounds = np.eye(4)[np.zeros(25, dtype=int)], 0
    while rounds < 200:
        new = greedy(P, r, evaluate(P, r, pi, gamma)[0], gamma, rng)
        rounds += 1
        if (new == pi).all():
            break
        pi = new
    pi, kept = np.eye(4)[np.zeros(25, dtype=int)], 0
    while True:
        new = keep_if_tied(P, r, evaluate(P, r, pi, gamma)[0], gamma, pi)
        kept += 1
        if (new == pi).all():
            break
        pi = new
    print(f"{seed:4d} {rounds:27d} {kept:33d}")
