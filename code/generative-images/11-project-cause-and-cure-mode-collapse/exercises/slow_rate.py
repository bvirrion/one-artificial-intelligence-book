"""Exercise 7: is the slow generator collapsed or only slow? Width 32, rate 1e-4, trained four
times longer (24,000 steps), seeds 0 and 1."""
import _path  # noqa: F401
from s03_collapse import score, train

for seed in (0, 1):
    for steps in (6000, 24000):
        modes, quality = score(train(seed, g_lr=1e-4, steps=steps))
        print(f"seed {seed}, {steps:5d} steps: {modes:2d} modes, quality {quality:.3f}")
