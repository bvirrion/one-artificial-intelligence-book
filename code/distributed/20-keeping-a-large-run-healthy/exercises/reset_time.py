"""Exercise 7: the short window's length. A jump of 0.15 lasts 200 steps, then goes; for each short window, the false
alarms a week, the delay to fire, and the reset time: how long the alert goes on firing after the fault has gone."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from sim import STEP, clean, episodes, faulty, window_mean  # noqa: E402


def rule(run, short, level=0.05):
    before = window_mean(run["loss"], 600, 100)
    return (window_mean(run["loss"], 60, 0) - before > level) & (window_mean(run["loss"], short, 0) - before > level)


cleans = [clean(seed) for seed in range(1, 6)]
for short in (1, 5, 15, 60):
    false = np.mean([len(episodes(rule(run, short))) for run in cleans])
    fire, reset = [], []
    for seed in range(400, 410):
        run = faulty(seed, "jump", 20_000)
        run["loss"][20_200:] -= 0.15  # the fault goes after 200 steps
        firing = rule(run, short)
        fire.append(np.flatnonzero(firing[20_000:])[0])
        reset.append(np.flatnonzero(~firing[20_200:])[0])
    print(f"short window {short:2} steps: {false:5.1f} false alarms a week;",
          f"fires after {np.median(fire) * STEP / 60:4.1f} min;",
          f"stops {np.median(reset) * STEP / 60:4.1f} min after the fault has gone")
