"""Exercise 5: eight options to the far corners of the rooms, against primitives alone and the hallway options."""
from collections import deque

import numpy as np
from _load import load

ns = load("s09_discount.py")
step, room, CELLS = ns["step"], ns["room"], ns["CELLS"]


def corner_options():
    """Per room, a shortest-path policy to each of the two corners farthest from the room's hallways."""
    options = []
    for k in range(4):
        cells = [s for s in range(len(CELLS)) if room(s) == k]
        halls = [h for h in ns["HALLS"] if any(step(h, a) in cells for a in range(4))]
        far = lambda s, halls=halls: sum(abs(CELLS[s][0] - CELLS[h][0]) + abs(CELLS[s][1] - CELLS[h][1]) for h in halls)  # noqa: E731
        for target in sorted(cells, key=far)[-2:]:
            policy, frontier = {}, deque([target])
            while frontier:
                t = frontier.popleft()
                for s in cells:
                    for a in range(4):
                        if s != target and s not in policy and step(s, a) == t:
                            policy[s] = a
                            frontier.append(s)
            options.append((k, target, policy))
    return options


for name, opts in (("primitives only", []), ("hallway options", ns["hallway_options"]()),
                   ("corner options", corner_options())):
    steps = np.array([ns["smdp_q"](opts, seed=seed)[0] for seed in range(10)])
    print(f"{name:15s}, 10 seeds: steps per episode, episodes 1-10 {steps[:, :10].mean():6.1f}, 251-300 "
          f"{steps[:, 250:].mean():5.1f}")
