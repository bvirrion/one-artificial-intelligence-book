"""Weekend problem: the price of exploring, in closed form and by an exact solve on the grid."""
import random
from functools import partial

import numpy as np
from common import functions

ROWS, N, DROP = 4, 10, 100.0
COLS = N + 2
SIZE = ROWS * COLS
START, GOAL = SIZE - COLS, SIZE - 1
DROPS = set(range(START + 1, GOAL))
MOVES = ((-1, 0), (0, 1), (1, 0), (0, -1))


def move(s, a, drop):
    r = min(max(s // COLS + MOVES[a][0], 0), ROWS - 1)
    c = min(max(s % COLS + MOVES[a][1], 0), COLS - 1)
    to = r * COLS + c
    if to in DROPS:
        return START, -drop, False
    return to, -1.0, to == GOAL


def route(s, row):
    """The fixed route: climb to the row, fly right along it, then come down."""
    r, c = divmod(s, COLS)
    if c == COLS - 1:
        return 2
    return 0 if r > row else 2 if r < row else 1


def exact(eps, row, drop=DROP):
    """Return from the start of the epsilon-greedy version of a route, by a linear solve."""
    live = [s for s in range(SIZE) if s not in DROPS and s != GOAL]
    index = {s: i for i, s in enumerate(live)}
    P, r = np.zeros((len(live), len(live))), np.zeros(len(live))
    for s in live:
        best = route(s, row)
        for a in range(4):
            chance = eps / 4 + (1 - eps) * (a == best)
            to, reward, done = move(s, a, drop)
            r[index[s]] += chance * reward
            if not done:
                P[index[s], index[to]] += chance
    return np.linalg.solve(np.eye(len(live)) - P, r)[index[START]]


def closed(eps, length=N, extra=3, drop=DROP):
    """The model: length risky moves, each falling with chance p = eps / 4, and extra safe moves."""
    p = eps / 4
    q = (1 - p) ** length
    return -((1 - q) * ((1 - p) / p + drop) / q) - extra


def crossing(short, safe, low=1e-4, high=0.9):
    """The epsilon where two return curves meet, by bisection."""
    for _ in range(60):
        mid = (low + high) / 2
        low, high = (mid, high) if short(mid) > safe(mid) else (low, mid)
    return (low + high) / 2


edge, safe = ROWS - 2, ROWS - 3
print(f"corridor of {N} squares, drop {DROP:.0f}: edge route and one row higher")
print("eps    model edge  exact edge  exact safe")
for eps in (0.001, 0.005, 0.01, 0.05, 0.1, 0.2):
    print(f"{eps:5.3f}  {closed(eps):10.2f}  {exact(eps, edge):10.2f}  {exact(eps, safe):10.2f}")
print(f"crossing, exact: {crossing(lambda e: exact(e, edge), lambda e: exact(e, safe)):.5f}")
print(f"crossing, model edge against 2 more moves: {crossing(closed, lambda e: -(N + 5.0)):.5f}")
print(f"small-eps rule 8 / (N * (DROP + (N - 1) / 2)): {8 / (N * (DROP + (N - 1) / 2)):.5f}")
for drop in (10.0, 1000.0):
    x = crossing(partial(exact, row=edge, drop=drop), partial(exact, row=safe, drop=drop))
    print(f"drop {drop:6.0f}: exact crossing {x:.5f}, rule {8 / (N * (drop + (N - 1) / 2)):.5f}")

g = functions("s03_sarsa.py", "\n\nq, returns = sarsa(random.Random(0))")
print("SARSA, 1500 episodes, alpha 0.1: eps, greedy moves in 100 runs (13 edge, 15 safe)")
for eps in (0.002, 0.02, 0.1):
    moves = []
    for seed in range(100):
        q = g["sarsa"](random.Random(seed), 1500, 0.1, eps)[0]
        moves.append(len(g["path_of"](q)) - 1)
    other = 100 - moves.count(13) - moves.count(15)
    print(f"{eps:5.3f}  13: {moves.count(13):3d}  15: {moves.count(15):3d}  other: {other:3d}")
