"""Exercise 8: what a critic that cannot see the clock learns when the time limit counts as a fall."""
import contextlib
import io
import runpy

import numpy as np
from _load import STEPS

GAMMA, LIMIT = 0.99, 500
truth = [(1 - GAMMA ** (LIMIT - t)) / (1 - GAMMA) for t in range(LIMIT)]  # value t steps in, if it never falls
print(f"value at t = 0: {truth[0]:.2f}; at t = 450: {truth[450]:.2f}; mean over t: {np.mean(truth):.2f}")
closed = (1 - GAMMA * (1 - GAMMA**LIMIT) / (LIMIT * (1 - GAMMA))) / (1 - GAMMA)
print(f"closed form of the mean: {closed:.2f}")
with contextlib.redirect_stdout(io.StringIO()):
    ns = runpy.run_path(str(STEPS / "s08_tighter.py"), run_name="__main__")
for name, change in (("right", ("", "", "")), ("time limit as a fall", ns["MUTANTS"]["time limit as a fall"])):
    runs = ns["acceptance_run"](*change)
    values = [run["value"] for run in runs]
    print(f"{name:21s} critic at the start, 10 seeds: {min(values):.1f} to {max(values):.1f}, "
          f"median {np.median(values):.1f}")
