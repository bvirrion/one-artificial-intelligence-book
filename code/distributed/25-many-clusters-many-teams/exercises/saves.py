"""Exercise 5: quotas that lend, as in s09, when borrowed jobs save every half hour, every two hours, or never."""
import dataclasses

import _path  # noqa: F401
from lab.schedsim import simulate
from teams import QUOTA, SLOTS, borrow, jobs

for every in (0.5, 2.0, None):
    work = [dataclasses.replace(j, every=every) for j in jobs(seed=1)]
    r = simulate(work, SLOTS, borrow(QUOTA), preempt=True, window=max(j.arrival for j in work))
    waits = {t: [r.wait(j) for j in work if j.team == t] for t in QUOTA}
    label = "never" if every is None else f"every {every} h"
    print(f"saves {label:11s}: {r.stops:3d} stops, {r.lost:5.0f} slot-hours lost ({r.lost / r.allocated:.1%} of those"
          f" held), mean wait " + ", ".join(f"{t} {sum(w) / len(w):4.1f} h" for t, w in waits.items()))
