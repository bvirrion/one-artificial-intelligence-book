"""Exercise: the exact online returns. Epsilon-greedy on Q*, and the best epsilon-soft policy."""
import numpy as np
from common import functions

g = functions("s01_cliff.py", "\n\nbest = optimal()")
step, optimal = g["step"], g["optimal"]
SIZE, START, GOAL, CLIFF = 48, g["START"], g["GOAL"], g["CLIFF"]
LIVE = [s for s in range(SIZE) if s not in CLIFF and s != GOAL]
SPOT = {s: i for i, s in enumerate(LIVE)}


def evaluate(greedy, eps):
    """Q and V of the epsilon-greedy version of a deterministic policy, by a linear solve."""
    P, r = np.zeros((len(LIVE), len(LIVE))), np.zeros(len(LIVE))
    for s in LIVE:
        for a in range(4):
            chance = eps / 4 + (1 - eps) * (a == greedy[s])
            to, reward, done = step(s, a)
            r[SPOT[s]] += chance * reward
            if not done:
                P[SPOT[s], SPOT[to]] += chance
    v = np.linalg.solve(np.eye(len(LIVE)) - P, r)
    return v


def improve(v):
    """The action that is greedy with respect to the one-step look-ahead of v."""
    out = {}
    for s in LIVE:
        look = []
        for a in range(4):
            to, reward, done = step(s, a)
            look.append(reward + (0.0 if done else v[SPOT[to]]))
        out[s] = int(np.argmax(look))
    return out


q = optimal()
edge = {s: max(range(4), key=lambda a: q[s][a]) for s in LIVE}
print("eps    Q* played eps-greedy   best eps-soft   rounds")
for eps in (0.01, 0.05, 0.1, 0.2):
    v_edge = evaluate(edge, eps)[SPOT[START]]
    greedy, rounds = dict(edge), 0
    while True:
        rounds += 1
        better = improve(evaluate(greedy, eps))
        if better == greedy:
            break
        greedy = better
    print(f"{eps:4.2f}  {v_edge:20.2f}  {evaluate(greedy, eps)[SPOT[START]]:14.2f}  {rounds:7d}")
s, seen = START, [START]
while s != GOAL and len(seen) < 40:
    s, _, _ = step(s, greedy[s])
    seen.append(s)
print("best soft route at eps 0.2:", len(seen) - 1, "moves")
