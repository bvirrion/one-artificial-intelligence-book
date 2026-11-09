"""Simulated: the price of a quicker alert. For each level, false alarms a week on clean runs, and the median delay
to catch a climbing loss, for the one-window rise of s02 and the two-window rule of s03."""
import numpy as np
from s02_threshold import rise
from s03_rules import loss_high
from sim import STEP, clean, episodes, faulty

RULES = {"one window": lambda run, level: rise(run) > level, "two windows": loss_high}
rng = np.random.default_rng(9)
starts = [int(rng.integers(5_000, 50_000)) for _ in range(10)]
cleans = [clean(seed) for seed in range(1, 6)]
print(f"{'rule':12} {'level':>6} {'false alarms a week':>20} {'delay to catch a climb':>23}")
for name, rule in RULES.items():
    for level in (0.05, 0.075, 0.1, 0.125, 0.15):
        false = np.mean([len(episodes(rule(run, level))) for run in cleans])
        delays = []
        for i, at in enumerate(starts):
            fired = episodes(rule(faulty(100 + i, "climb", at), level))
            delays.append((fired[fired >= at][0] - at) * STEP / 60)
        print(f"{name:12} {level:6.3f} {false:20.1f} {np.median(delays):19.1f} min")
