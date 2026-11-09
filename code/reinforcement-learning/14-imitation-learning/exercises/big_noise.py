"""Exercise 6: noise injection with larger noise: what the demonstrations earn, and how the clone drives."""
import numpy as np
from _load import load

ns = load("s09_noise.py")
for noise in (0.2, 0.5, 1.0, 2.0):
    laps = [ns["drive"](ns["noisy_expert"](noise, lap), lap) for lap in range(40)]
    states = np.concatenate([s for _, s, _ in laps])
    clone = ns["Clone"](states, np.array([ns["expert"](s) for s in states]))
    print(f"noise {noise:3.1f}: demonstrations off the road on {sum(off for *_, off in laps)} of 40, "
          f"{len(states)} pairs; clone off on {ns['off_road'](clone)} of 20")
