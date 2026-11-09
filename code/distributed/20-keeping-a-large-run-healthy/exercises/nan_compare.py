"""Exercise 2: every comparison with NaN is false, so "loss above a level" never fires on a NaN loss."""
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from s03_rules import window_mean  # noqa: E402
from sim import STEP, faulty  # noqa: E402

nan = math.nan
print("nan > 0.05:", nan > 0.05, " nan <= 0.05:", nan <= 0.05, " not (nan <= 0.05):", not (nan <= 0.05))


def loss_not_low(run, level=0.05):
    """The same two windows, written so that NaN fires: the rule is 'not known to be fine'."""
    before = window_mean(run["loss"], 600, 100)
    return ~(window_mean(run["loss"], 60, 0) - before <= level) & ~(window_mean(run["loss"], 5, 0) - before <= level)


run = faulty(100, "nan", 30_000)
fired = np.flatnonzero(loss_not_low(run)[1000:]) + 1000
print(f"rewritten rule: first fires at step {fired[0]}, {(fired[0] - 29_999) * STEP / 60:.1f} min after the fault;",
      f"steps firing before it: {int((fired < 30_000).sum())}")
