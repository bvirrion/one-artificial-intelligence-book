"""Exercise 7: the hash-count bonus with its return cut at every episode end, time limit included, and never cut,
against s06, which cuts at the goal only; three seeds each, about 2 minutes a setting."""
import numpy as np
from _load import load

CALL = "gae(r + intrinsic, values, next_values, goal, done)"
for name, new in (("cut at the goal (s06)", CALL),
                  ("cut at every episode end", "gae(r + intrinsic, values, next_values, done, done)"),
                  ("never cut", "gae(r + intrinsic, values, next_values, torch.zeros_like(goal), done)")):
    ns = load("s06_hash.py", [(CALL, new)])
    runs = [ns["explore"](seed, ns["BONUSES"]["count"](False)) for seed in range(3)]
    right = [np.array(run["visits"])[5:].sum() / np.sum(run["visits"]) for run in runs]
    print(f"{name:25s}: first goal at {[run['first'] for run in runs]}; goals in the last 10 batches "
          f"{[sum(run['goals'][-10:]) for run in runs]}; right room {', '.join(f'{x:.0%}' for x in right)}")
