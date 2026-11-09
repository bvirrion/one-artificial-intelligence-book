"""Exercise 8: step 12's month, and a page on 6 h and 30 min at four thresholds: when does it see the slow fault,
and how often does it fire with no fault, on the month as it is and on one whose normal failures are four times as
common?"""
import io
import runpy
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

STEP = str(Path(__file__).parents[1] / "steps" / "s12_burn_alert.py")
for normal in (0.0002, 0.0008):
    with redirect_stdout(io.StringIO()):
        s12 = runpy.run_path(STEP, run_name="exercise")
    names = s12["burn"].__globals__
    share = np.full(30 * 1440, normal)
    for start, length, bad in s12["FAULTS"].values():
        share[start:start + length] = bad
    names["errors"] = np.random.default_rng(12).binomial(s12["PER_MINUTE"], share)
    slow_start, slow_length, _ = s12["FAULTS"]["slow"]
    long, short = s12["burn"](360), s12["burn"](30)
    print(f"normal failures {normal:.2%}:")
    for threshold in (1.0, 2.0, 3.0, 6.0):
        firing = (long > threshold) & (short > threshold)
        rises = np.flatnonzero(firing[1:] & ~firing[:-1]) + 1
        seen = [m - slow_start for m in rises if slow_start <= m < slow_start + slow_length]
        print(f"  over {threshold}: slow fault {f'after {seen[0]} min' if seen else 'never'}; "
              f"{np.sum(~s12['in_fault'][rises])} alerts with no fault")
