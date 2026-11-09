"""Exercise 6: the hallway options alone, with the paper's initiation sets (a hallway leading into the room may start
an option, with a first move into the room); the goal inside a room, then in a hallway."""
import numpy as np
from _load import load

ONLY = [("c < 4 or s in options[c - 4][2]]\n            best", "c >= 4 and s in options[c - 4][2]]\n            best"),
        ("d < 4 or s2 in options[d - 4][2]", "d >= 4 and s2 in options[d - 4][2]")]
for goal in ((9, 9), (7, 9)):
    ns = load("s09_discount.py", ONLY + [("INDEX[(9, 9)]", f"INDEX[{goal}]")])
    options = ns["hallway_options"]()
    for k, target, policy in options:  # the paper's initiation set: also the other hallway into the room
        for h in ns["HALLS"]:
            for a in range(4):
                if h != target and ns["room"](ns["step"](h, a)) == k:
                    policy[h] = a
    steps = np.array([ns["smdp_q"](options, seed=seed)[0] for seed in range(5)])
    print(f"goal {goal}, options only, 5 seeds: steps per episode, episodes 1-10 {steps[:, :10].mean():6.1f}, "
          f"251-300 {steps[:, 250:].mean():6.1f}; episodes cut at 2,000 steps {(steps >= 2000).mean():.1%}")
