import numpy as np

ROWS, COLS = 4, 12
START, GOAL, N = 36, 47, ROWS * COLS
CLIFF = set(range(37, 47))
MOVES = ((-1, 0), (0, 1), (1, 0), (0, -1))
GAMMA, SLIP = 0.95, 0.1  # the paper's theorem needs a discount; a slip makes the world random


def model():
    """For each square and move: next square, reward, and whether the episode ends."""
    to, r, end = np.zeros((N, 4), int), np.full((N, 4), -1.0), np.zeros((N, 4), bool)
    for s in range(N):
        for a in range(4):
            row = min(max(s // COLS + MOVES[a][0], 0), ROWS - 1)
            col = min(max(s % COLS + MOVES[a][1], 0), COLS - 1)
            to[s, a] = row * COLS + col
            end[s, a] = to[s, a] == GOAL
            if to[s, a] in CLIFF:
                to[s, a], r[s, a] = START, -100.0
    return to, r, end


TO, R, END = model()
LIVE = np.array([s for s in range(N) if s != GOAL and s not in CLIFF])


def optimal(sweeps=400):
    """Q* with the slip: an intended move happens, or with chance SLIP a uniform one does."""
    q = np.zeros((N, 4))
    for _ in range(sweeps):
        each = R + GAMMA * ~END * q.max(axis=1)[TO]
        q[LIVE] = ((1 - SLIP) * each + SLIP * each.mean(axis=1, keepdims=True))[LIVE]
    return q


def run(schedule, sweeps, runs=100, seed=0):
    """Update every pair once per sweep, from one sampled move, over many runs at once."""
    rng = np.random.default_rng(seed)
    best = optimal()
    q = np.zeros((runs, N, 4))
    rows = np.arange(runs)[:, None, None]
    grid = LIVE[:, None]
    errors = {}
    for n in range(1, sweeps + 1):
        slipped = rng.random((runs, LIVE.size, 4)) < SLIP
        move = np.where(slipped, rng.integers(0, 4, (runs, LIVE.size, 4)), np.arange(4))
        to, r, end = TO[grid, move], R[grid, move], END[grid, move]
        target = r + GAMMA * ~end * q.max(axis=2)[rows, to]
        q[:, LIVE] += schedule(n) * (target - q[:, LIVE])
        if n in CHECKS:
            errors[n] = np.abs(q[:, LIVE] - best[LIVE]).max(axis=(1, 2))
    return errors


CHECKS = (10, 100, 1000, 3000, 10000)


SCHEDULES = (("0.1 constant", lambda n: 0.1), ("1/n^0.7", lambda n: n**-0.7),
             ("1/n", lambda n: 1 / n), ("1/n^2", lambda n: 1 / n**2))

print("largest error over all pairs against Q*, median of 100 runs, by sweep")
print("schedule        " + "".join(f"{n:>8d}" for n in CHECKS))
for name, schedule in SCHEDULES:
    errors = run(schedule, CHECKS[-1])
    print(f"{name:16s}" + "".join(f"{np.median(errors[n]):8.3f}" for n in CHECKS))
