"""Exercise: SARSA with both schedules decaying. Does it reach the best path in time?"""
import random

from common import functions

g = functions("s11_decay.py", '\n\nprint("eps rule')
act, step, table, greedy_return = g["act"], g["step"], g["table"], g["greedy_return"]
START = g["START"]


def run(rng, episodes, power_eps, power_alpha, c=0.9):
    q, visits, pairs = table(), [0] * 48, [[0] * 4 for _ in range(48)]
    for _ in range(episodes):
        s, done = START, False
        visits[s] += 1
        a = act(q, s, c / visits[s] ** power_eps, rng)
        while not done:
            to, r, done = step(s, a)
            visits[to] += 1
            b = act(q, to, c / visits[to] ** power_eps, rng)
            pairs[s][a] += 1
            target = r if done else r + q[to][b]
            q[s][a] += pairs[s][a] ** -power_alpha * (target - q[s][a])
            s, a = to, b
    return q


print("eps power, alpha power, episodes, runs of 100 on the best path, median test")
for power_eps, power_alpha in ((0.5, 0.0), (0.5, 0.7), (0.3, 0.7)):
    for episodes in (500, 3000):
        test = [greedy_return(run(random.Random(seed), episodes, power_eps, power_alpha))
                for seed in range(100)]
        print(f"{power_eps:.1f} {power_alpha:.1f} {episodes:5d} {test.count(-13.0):4d} {sorted(test)[50]:7.1f}")
