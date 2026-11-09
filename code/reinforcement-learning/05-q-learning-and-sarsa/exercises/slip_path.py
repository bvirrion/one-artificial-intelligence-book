"""Exercise: how much slip moves the optimal path off the edge?"""
import numpy as np
from common import functions

g = functions("s01_cliff.py", "\n\nbest = optimal()")
step, CLIFF, GOAL, START = g["step"], g["CLIFF"], g["GOAL"], g["START"]
SIZE = 48


def values(slip, sweeps=3000):
    q = np.zeros((SIZE, 4))
    table = [[step(s, a) for a in range(4)] for s in range(SIZE)]
    to = np.array([[t[0] for t in row] for row in table])
    r = np.array([[t[1] for t in row] for row in table])
    end = np.array([[t[2] for t in row] for row in table])
    live = np.array([s not in CLIFF and s != GOAL for s in range(SIZE)])
    for _ in range(sweeps):
        each = r + ~end * q.max(axis=1)[to]
        new = (1 - slip) * each + slip * each.mean(axis=1, keepdims=True)
        q[live] = new[live]
    return q


def highest_row(slip):
    """The top row the greedy path reaches: 2 is the edge, 0 is the far wall."""
    q = values(slip)
    s, rows = START, []
    for _ in range(60):
        s = step(s, int(np.argmax(q[s])))[0]
        rows.append(s // 12)
        if s == GOAL:
            break
    return min(rows), float(q[START].max())


print("slip  top row of the path  value at the start")
for slip in (0.0, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1):
    row, v = highest_row(slip)
    print(f"{slip:5.3f}  {row:19d}  {v:18.2f}")
