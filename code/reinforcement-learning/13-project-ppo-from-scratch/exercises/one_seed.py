"""Exercise 7: each removal judged on one seed at a time, against the verdict of all ten."""
import contextlib
import io
import runpy

import numpy as np
from _load import STEPS

with contextlib.redirect_stdout(io.StringIO()):
    ns = runpy.run_path(str(STEPS / "s09_ablation.py"), run_name="__main__")
base = [np.mean([row["greedy"] for row in run["dashboard"]]) for run in ns["acceptance_run"]()]
print("removed            mean greedy in training, by seed: removed minus kept; seeds that look worse; median")
for name, change in ns["REMOVALS"].items():
    runs = ns["acceptance_run"](*change)
    diff = [np.mean([row["greedy"] for row in run["dashboard"]]) - b for run, b in zip(runs, base, strict=True)]
    worse = sum(d < 0 for d in diff)
    print(f"{name:18s} {min(diff):7.1f} to {max(diff):6.1f}; {worse:2d} of 10 worse; median {np.median(diff):7.1f}")
