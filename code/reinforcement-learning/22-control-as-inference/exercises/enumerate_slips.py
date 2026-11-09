"""Exercise 6: the posterior slip of the move right from (1, 1) at step 1, by enumerating every trajectory of 5
steps with its dice, against the backward messages of s06."""
import itertools

import numpy as np
from _load import load

ns = load("s06_ice.py")
P, R, start, goal = ns["grid"](0.3)
COLS, T, ICE, PIT = ns["COLS"], 5, ns["COLS"] + 1, 2 * ns["COLS"] + 1


def trajectories(actions):
    """Every outcome of the dice for one action sequence: (states visited, probability, return)."""
    branches = [((start,), 1.0, 0.0)]
    for a in actions:
        branches = [(states + (s2,), p * P[states[-1], a, s2], g + R[states[-1], a])
                    for states, p, g in branches for s2 in np.flatnonzero(P[states[-1], a])]
    return branches


for alpha in (0.3, 1.0):
    moved = slipped = 0.0
    for actions in itertools.product(range(4), repeat=T):
        if actions[1] != 1:
            continue
        for states, p, g in trajectories(actions):
            if states[1] == ICE:
                weight = p * np.exp(g / alpha)
                moved += weight
                slipped += weight * (states[2] == PIT)
    messages = ns["inference"](P, R, T, alpha)[2][1][ICE, 1, PIT]
    print(f"alpha {alpha}: by enumeration {slipped / moved:.6e}; by the backward messages {messages:.6e}")
