"""A new file: one number against another: the share of slots allocated, and the share doing work, on a busy week."""
import random
from dataclasses import replace
from functools import partial

from lab.schedsim import backfill, priority, simulate, workload

SLOTS = 64
rng = random.Random(2)
jobs = []
for j in workload(seed=0, n=3000, slots=SLOTS, load=0.95, teams=("prod", "res", "res", "res")):
    if j.size <= 8 and rng.random() < 0.15:  # an interactive session: a notebook holding its slots, mostly idle
        jobs.append(replace(j, team="notebook", useful=0.1))
    else:  # a training job that waits for its data part of the time, chapter 10's stall: 0 to 30 per cent
        jobs.append(replace(j, priority=int(j.team == "prod"), useful=1 - rng.uniform(0.0, 0.3)))
result = simulate(jobs, SLOTS, partial(priority, then=backfill), preempt=True)  # stopped jobs do not save
held = result.allocated
stalls = (result.idle.get("prod", 0) + result.idle.get("res", 0)) / held
print(f"allocation rate {result.allocation_rate:.0%}; of the allocated slot-hours:")
print(f"  working {result.useful / held:.0%}, stalled on data {stalls:.0%}, "
      f"idle in sessions {result.idle.get('notebook', 0) / held:.0%}, lost to stops {result.lost / held:.0%}")
print(f"useful utilisation {result.utilisation:.0%}")
