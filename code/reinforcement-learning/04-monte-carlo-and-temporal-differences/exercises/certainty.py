"""Exercise 6: batch TD against the solve of the model counted from the same episodes."""
import numpy as np
from common import functions

f = functions()
STATES, walk = f["STATES"], f["walk"]


def counted_model(episodes):
    counts, pay, visits = np.zeros((STATES, STATES)), np.zeros(STATES), np.zeros(STATES)
    for steps in episodes:
        for s, r, to in steps:
            visits[s] += 1
            pay[s] += r
            if to is not None:
                counts[s, to] += 1
    seen = np.maximum(visits, 1)
    return np.linalg.solve(np.eye(STATES) - counts / seen[:, None], pay / seen)


def batch_td(episodes, alpha=0.001):
    v = np.zeros(STATES)
    while True:
        change = np.zeros(STATES)
        for steps in episodes:
            for s, r, to in steps:
                target = r if to is None else r + v[to]
                change[s] += alpha * (target - v[s])
        v += change
        if np.abs(change).max() < 1e-9:
            return v


print("episodes  largest |batch TD - counted model|   RMS batch TD   RMS batch every-visit Monte Carlo")
every = functions("s02_every_visit.py", "\ntruth = exact()")["every_visit"]
truth = f["exact"]()
for n in (10, 30, 100):
    gaps, td, mc = [], [], []
    for seed in range(20):
        rng = np.random.default_rng(seed)
        data = [walk(rng) for _ in range(n)]
        v = batch_td(data)
        gaps.append(np.abs(v - counted_model(data)).max())
        td.append(f["rms"](v, truth))
        mc.append(f["rms"](every(data), truth))
    print(f"{n:8d} {max(gaps):26.1e} {np.mean(td):20.4f} {np.mean(mc):20.4f}")
