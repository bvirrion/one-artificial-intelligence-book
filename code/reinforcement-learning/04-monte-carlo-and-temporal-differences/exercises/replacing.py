"""Exercise 4: replacing traces against accumulating traces, offline, on the 19-state walk."""
import numpy as np
from common import functions

f = functions("s12_traces.py", "\nrng = np.random.default_rng(0)")
STATES, walk, rms, TRUTH = f["STATES"], f["walk"], f["rms"], f["TRUTH"]


def replacing(episodes, lam, alpha):
    v = np.zeros(STATES)
    for states, rewards in episodes:
        change, trace = np.zeros(STATES), np.zeros(STATES)
        for t, r in enumerate(rewards):
            to = states[t + 1]
            delta = r + (0.0 if to is None else v[to]) - v[states[t]]
            trace[states[t]] = 1.0  # the one changed line
            change += alpha * delta * trace
            trace *= lam
        v += change
    return v


print("alpha lambda  accumulating  replacing   (RMS after 10 episodes, 50 runs)")
for alpha in (0.05, 0.2, 0.4):
    for lam in (0.4, 0.8, 0.9, 1.0):
        a, b = 0.0, 0.0
        for seed in range(50):
            rng = np.random.default_rng(seed)
            data = [walk(rng) for _ in range(10)]
            a += rms(f["backward"](data, lam, alpha), TRUTH) / 50
            b += rms(replacing(data, lam, alpha), TRUTH) / 50
        print(f"{alpha:5.2f} {lam:6.1f} {a:12.3f} {b:10.3f}")
