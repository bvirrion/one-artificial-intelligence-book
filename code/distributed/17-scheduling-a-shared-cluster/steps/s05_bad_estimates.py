"""A new file: backfill when the time limits that jobs ask for are wrong by a factor, on the shared workload."""
import random
from dataclasses import replace
from statistics import mean

from lab.schedsim import DAY, backfill, fifo, simulate, workload

SLOTS = 64
jobs = workload(seed=0, n=3000, slots=SLOTS, load=0.9)
rng = random.Random(1)
ASKED = {  # each job's limit as a function of its true runtime
    "exact": lambda r: r,
    "x2": lambda r: 2 * r,
    "x4": lambda r: 4 * r,
    "x8": lambda r: 8 * r,
    "x1 to x8": lambda r: r * rng.uniform(1, 8),
    "the 7-day cap": lambda r: 7 * DAY,
}
first = simulate(jobs, SLOTS, fifo)
print(f"fifo: mean wait {mean(first.wait(j) for j in jobs):.1f} h, whatever the limits")
for name, ask in ASKED.items():
    asked = [replace(j, requested=ask(j.runtime)) for j in jobs]
    result = simulate(asked, SLOTS, backfill)
    waits = [result.wait(j) for j in asked]
    large = mean(result.wait(j) for j in asked if j.size >= 16)
    print(f"backfill, limits {name:<13} mean wait {mean(waits):5.1f} h, large jobs {large:5.1f} h, "
          f"allocated {result.allocation_rate:.0%}")
