"""Exercise 3: the clone without standardised inputs, on the same 40 laps and 20 roads."""
import numpy as np
from _load import load

ns = load("s09_noise.py", [("self.mean, self.sd = states.mean(0), states.std(0) + 1e-8",
                               "self.mean, self.sd = np.zeros(3), np.ones(3)")])
states, actions = ns["record"](ns["expert"], range(40))
clone = ns["Clone"](states, actions)
print(f"raw inputs: off the road on {ns['off_road'](clone)} of 20 roads")
for offset in (0.05, 0.2, 0.4):
    print(f"  turn at offset {offset:.2f} m on a straight road: {clone(np.array([offset, 0.0, 0.0])):.3f}")
