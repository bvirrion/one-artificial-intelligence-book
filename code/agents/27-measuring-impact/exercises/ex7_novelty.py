"""Exercise 7: an effect that fades, 0.16 for the first four weeks after launch and 0.06
after, estimated by holdouts of 4, 8, 26 and 43 weeks; the mean over 100 draws of the desk."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from desk import LAUNCH, WEEKS, desk  # noqa: E402
from lab.evalstats import unpaired_diff  # noqa: E402

LENGTHS = (4, 8, 26, 43)
effect = np.where(np.arange(WEEKS) < LAUNCH + 4, 0.16, 0.06)  # one effect for each week
found = {n: [] for n in LENGTHS}
for seed in range(100):
    tickets, joined, held = desk(effect=effect, seed=seed)
    known = joined < LAUNCH
    for weeks in LENGTHS:
        rate = tickets[known, LAUNCH:LAUNCH + weeks].sum(1) / weeks
        holdout = rate[held[known]]
        found[weeks].append(unpaired_diff(rate[~held[known]], holdout).interval.estimate
                            / holdout.mean())
for weeks in LENGTHS:
    mean, sd = np.mean(found[weeks]), np.std(found[weeks])
    print(f"{weeks:2} weeks: estimate {mean:+.3f} (sd {sd:.3f}), "
          f"true average over them {-effect[LAUNCH:LAUNCH + weeks].mean():+.3f}")
print(f"the effect from week {LAUNCH + 4} on: -0.060")
