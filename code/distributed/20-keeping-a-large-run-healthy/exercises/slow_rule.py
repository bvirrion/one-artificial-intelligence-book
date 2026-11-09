"""Exercise 8: the game day's gap. A rule on the step time, in two windows like the loss rule, played on the game
day's slow machine and on ten clean weeks."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from sim import STEP, clean, episodes, faulty, window_mean  # noqa: E402


def step_slow(run, factor=1.1):
    """Steps take `factor` times as long, over 60 steps and over 5, as they did a little while ago."""
    took = np.diff(run["time"], prepend=run["time"][0] - STEP)
    before = window_mean(took, 600, 100)
    return (window_mean(took, 60, 0) > factor * before) & (window_mean(took, 5, 0) > factor * before)


print("false alarms a week:", np.mean([len(episodes(step_slow(clean(seed)))) for seed in range(1, 11)]))
run = faulty(204, "slow", 5000)  # the game day's sixth case
fired = episodes(step_slow(run))
print(f"slow machine from step 5000: fires at step {fired[fired >= 5000][0]},",
      f"{(run['time'][fired[fired >= 5000][0]] - run['time'][4999]) / 60:.1f} min later")
print("on the stall of the game day:", len(episodes(step_slow(faulty(201, "stall", 33_000)))), "alert(s)")
