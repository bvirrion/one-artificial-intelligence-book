"""Weekend problem: four ways to spend 2000 expert labels, each judged on 20 roads of 2000 steps, 5 seeds."""
import numpy as np
from _load import load

ns = load("s09_noise.py")
LAP, EPOCHS = 500, 300  # laps of 500 steps; 300 epochs of 8 minibatches, about the optimiser steps of s03


def laps(noise, seeds):
    """Expert laps with noise on the executed turn, labelled with the expert's own turn."""
    states = np.concatenate([ns["drive"](ns["noisy_expert"](noise, s), s, LAP)[1] for s in seeds])
    return states, np.array([ns["expert"](s) for s in states])


def dagger(states, actions, seed, budget=2000):
    """Fit, let the learner drive new roads, have the expert label what it saw, until the budget is spent."""
    learner, road = ns["Clone"](states, actions, seed, EPOCHS), 3000
    while len(states) < budget:
        new = ns["drive"](learner, road, LAP)[1][: budget - len(states)]
        states = np.concatenate([states, new])
        actions = np.concatenate([actions, [ns["expert"](s) for s in new]])
        learner, road = ns["Clone"](states, actions, seed, EPOCHS), road + 1
    return learner, len(states)


PLANS = {
    "cloning, 4 laps": lambda seed: (ns["Clone"](*laps(0.0, range(4)), seed, EPOCHS), 2000),
    "cloning 2 laps + DAgger": lambda seed: dagger(*laps(0.0, range(2)), seed),
    "noise 0.1, 4 laps": lambda seed: (ns["Clone"](*laps(0.1, range(4)), seed, EPOCHS), 2000),
    "noise 0.1, 2 laps + DAgger": lambda seed: dagger(*laps(0.1, range(2)), seed),
}
print("2000 labels each; off the road on 20 roads of 2000 steps, for net seeds 0 to 4")
for name, plan in PLANS.items():
    offs = []
    for seed in range(5):
        learner, used = plan(seed)
        assert used == 2000
        offs.append(int(ns["off_road"](learner)))
    print(f"  {name:27s} {offs}, in all {sum(offs)} of 100")
