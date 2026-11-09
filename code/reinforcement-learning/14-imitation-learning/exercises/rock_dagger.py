"""Exercise 7: DAgger on the road with the rock, the expert labelling each lap for a side drawn at random."""
import numpy as np
from _load import load

ns = load("s10_rock.py")


def relabel(learner, seeds):
    """The learner drives; the expert, with a side drawn per lap, labels every state it reaches."""
    states, actions = [], []
    for seed in seeds:
        side = np.random.default_rng(seed).choice([-1.0, 1.0])
        lap = ns["drive"](learner, seed)[1]
        states.append(lap)
        actions.append([ns["expert"](s, side) for s in lap])
    return np.concatenate(states), np.concatenate(actions)


def crashes(policy):
    return sum(ns["drive"](policy, road)[2] for road in range(100, 120))


states, actions = ns["record"](range(40))
learner = ns["Clone"](states, actions)
print(f"cloning, {len(states)} labels: crashes on {crashes(learner)} of 20")
for i in range(3):
    new_states, new_actions = relabel(learner, range(1000 + 10 * i, 1010 + 10 * i))
    states, actions = np.concatenate([states, new_states]), np.concatenate([actions, new_actions])
    learner = ns["Clone"](states, actions)
    print(f"DAgger iteration {i + 1}, {len(states)} labels: crashes on {crashes(learner)} of 20")
