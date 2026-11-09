"""Exercise 8: the noise floor of a constant step, alpha / (2 - alpha) times the variance of the target."""
import numpy as np
from common import functions

f = functions()
walk = f["walk"]
print("alpha   variance of V(C) over 400 runs   alpha / (2 - alpha) * 0.25")
for alpha in (0.05, 0.1, 0.3):
    finals = []
    for seed in range(400):
        rng = np.random.default_rng(seed)
        v = 0.5
        for _ in range(int(10 / alpha)):
            g = walk(rng)[-1][1]  # C is the start, so each episode gives C one first-visit return
            v += alpha * (g - v)
        finals.append(v)
    print(f"{alpha:5.2f} {np.var(finals):30.5f} {alpha / (2 - alpha) * 0.25:24.5f}")
