"""A new file: 64 slots as 8 nodes of 8; a job of more than one node takes whole nodes. Two ways to place."""
from statistics import mean

from lab.schedsim import Free, Job, backfill, simulate, workload

SLOTS, NODE = 64, 8
free = Free([5] * 8, node=NODE)  # three slots busy on every node
print(f"free: {free.free}, {free.total} in all; a job of 32 fits: {free.fits(Job('x', 32, 1.0))}")

jobs = workload(seed=0, n=3000, slots=SLOTS, load=0.9)
for name, node, fit in (("one pool", None, "first"), ("spread", NODE, "spread"), ("first fit", NODE, "first"),
                        ("best fit", NODE, "best")):
    result = simulate(jobs, SLOTS, backfill, node=node, fit=fit)
    large = mean(result.wait(j) for j in jobs if j.size >= 16)
    print(f"{name:<10} allocated {result.allocation_rate:.0%}, wait of 16-32 slots {large:5.1f} h, head blocked by "
          f"fragments {result.blocked:5.0f} h of {result.window:.0f}")
