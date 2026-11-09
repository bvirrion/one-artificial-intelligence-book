"""Exercise: how much does the behaviour policy matter to Q-learning's speed?"""
import random

from common import functions

g = functions("s06_hundred_runs.py", '\n\nprint("method')
act, step, table, greedy_return, spread = (g[k] for k in ("act", "step", "table", "greedy_return", "spread"))
START = g["START"]


def moves_needed(rng, eps, budget=60000, every=100):
    """Moves of behaviour until the greedy return is -13, checked every so many moves."""
    q, s = table(), START
    for moves in range(1, budget + 1):
        a = act(q, s, eps, rng)
        to, r, done = step(s, a)
        q[s][a] += 0.5 * ((r if done else r + max(q[to])) - q[s][a])
        s = START if done else to
        if moves % every == 0 and greedy_return(q) == -13.0:
            return float(moves)
    return float(budget)


print("eps   moves until the greedy path is best: low, median, high")
for eps in (0.05, 0.1, 0.3, 0.5, 1.0):
    print(f"{eps:4.2f}  {spread([moves_needed(random.Random(seed), eps) for seed in range(100)])}")
