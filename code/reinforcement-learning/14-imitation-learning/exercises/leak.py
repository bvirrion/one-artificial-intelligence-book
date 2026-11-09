"""Exercise 2: score the clone on held-out laps, and on frames held out at random from the same 50 laps."""
import numpy as np
from _load import load

ns = load("s03_clone.py")
states, actions = ns["record"](ns["expert"], range(50))


def score(train, test):
    clone = ns["Clone"](states[train], actions[train])
    err = clone.predict(states[test]) - actions[test]
    return float(np.mean(err**2)), float(np.mean(np.abs(err) < 0.02))


laps = np.arange(len(states)) < 40 * 600
frames = np.random.default_rng(0).permutation(len(states)) < 40 * 600
for name, train in (("by lap", laps), ("by frame", frames)):
    mse, agree = score(train, ~train)
    print(f"held out {name:8s}: mean squared error {mse:.2e}, within 0.02 on {agree:.2%}")
