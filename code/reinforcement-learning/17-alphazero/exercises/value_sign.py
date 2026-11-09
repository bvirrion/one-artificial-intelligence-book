"""Exercise 4: the value target stored from the other player's view. Train it, and look at what the losses and the
value head say."""
import numpy as np
from _load import load

ns = load("s09_noise.py")
positions = ns["test_positions"](100)
decided = [g for g in positions if ns["solve"](g) != 0]
for label, change in (("z for the mover", ()), ("z for the other player", ("float(w * player)", "float(-w * player)"))):
    net, log = ns["trained"](0, *change)
    agree = np.mean([np.sign(ns["evaluate"](net, g)[1]) == ns["solve"](g) for g in decided])
    print(f"{label:22s}: losses {log[0][1]:.3f} {log[0][2]:.3f} at iteration 1, {log[-1][1]:.3f} {log[-1][2]:.3f} "
          f"at 20; wrong in {log[-1][3]:.0%} raw, {log[-1][4]:.0%} with search; value sign right on "
          f"{agree:.0%} of {len(decided)} decided positions")
