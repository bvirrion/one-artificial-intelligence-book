"""Exercise 1: the two-window rule's delay on a jump of height h, by formula and on the simulator."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from s03_rules import delay  # noqa: E402
from sim import STEP, faulty  # noqa: E402

for h in (0.075, 0.15, 0.3, 0.6):
    # the 60-step mean has risen by h n / 60 after n steps: it passes 0.05 at n = 3 / h; the 5-step mean at 0.25 / h
    n = max(np.ceil(3 / h), np.ceil(0.25 / h))
    runs = []
    for seed in range(300, 310):
        run = faulty(seed, "jump", 20_000)
        run["loss"][20_000:] += h - 0.15  # the simulator's jump is 0.15: make it h
        d = delay(run, "loss high", 20_000)
        runs.append(np.nan if d is None else d)
    print(f"jump {h:5.3f}: formula {n:3.0f} steps, {n * STEP / 60:4.1f} min;",
          f"simulated median {np.nanmedian(runs):4.1f} min")
