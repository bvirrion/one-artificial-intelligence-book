"""The same version against itself (an A/A canary): one test at the end, against a look every 10 minutes."""
from statistics import NormalDist

import numpy as np

GOOD, RATE, SHARE, ALPHA = 0.80, 1.0, 0.05, 0.05  # as s08: a request a second, a canary of 5 %
Z = NormalDist().inv_cdf(1 - ALPHA)
rng = np.random.default_rng(4)


def run(new, hours=6, look=10, trials=4000):  # share of trials alarmed at the end, and at any look
    steps = hours * 60 // look
    n = RATE * 60 * look
    na, nb = round(n * SHARE), round(n * (1 - SHARE))
    a = rng.binomial(na, new, (trials, steps)).cumsum(1)
    b = rng.binomial(nb, GOOD, (trials, steps)).cumsum(1)
    ka, kb = na * np.arange(1, steps + 1), nb * np.arange(1, steps + 1)
    pool = (a + b) / (ka + kb)
    z = (b / kb - a / ka) / np.sqrt(pool * (1 - pool) * (1 / ka + 1 / kb))
    return (z[:, -1] > Z).mean(), (z > Z).any(1).mean()


for name, new in (("v1 against itself", GOOD), ("a 10 % drop", GOOD * 0.9)):
    end, any_look = run(new)
    print(f"{name:18}: alarms at the end of 6 hours {end:.1%}; at any of 36 looks {any_look:.1%}")
