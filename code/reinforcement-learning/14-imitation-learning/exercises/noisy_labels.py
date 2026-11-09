"""Exercise 5: noise injection that records the executed, noisy turn as the label instead of the expert's own."""
import numpy as np
from _load import load

ns = load("s09_noise.py")
for noise in (0.05, 0.1, 0.2):
    states, labels = [], []
    for lap in range(40):
        rng, executed = np.random.default_rng(lap), []

        def policy(obs, rng=rng, executed=executed, noise=noise):
            executed.append(ns["expert"](obs) + noise * rng.normal())
            return executed[-1]

        states.append(ns["drive"](policy, lap)[1])
        labels.append(executed[: len(states[-1])])
    clone = ns["Clone"](np.concatenate(states), np.concatenate(labels))
    turns = " ".join(f"{clone(np.array([y, 0.0, 0.0])):6.3f}" for y in (0.05, 0.2))
    print(f"noise {noise:4.2f}, executed turns as labels: off the road on {ns['off_road'](clone)} of 20; "
          f"turn at 0.05 and 0.2 m: {turns}")
