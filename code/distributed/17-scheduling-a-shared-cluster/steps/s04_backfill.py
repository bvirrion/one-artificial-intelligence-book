"""Change s03: two other policies on the same jobs: every job that fits, and EASY backfill."""
from statistics import mean

from lab.schedsim import DAY, backfill, fifo, greedy, quantile, simulate, workload

SLOTS = 64
jobs = workload(seed=0, n=3000, slots=SLOTS, load=0.9)
CLASSES = {"1": (1, 1), "2-8": (2, 8), "16-32": (16, 32)}


def report(name, result):
    """Mean and 95th-percentile wait in hours, the mean by size class, the longest wait of a large job in days."""
    waits = [result.wait(j) for j in jobs]
    line = f"{name:<8} wait {mean(waits):5.1f} h, 95th {quantile(waits, 0.95):5.1f} h | by slots:"
    for label, (lo, hi) in CLASSES.items():
        line += f" {label} {mean(result.wait(j) for j in jobs if lo <= j.size <= hi):5.1f} h"
    longest = max(result.wait(j) for j in jobs if j.size >= 16) / DAY
    print(line + f" | longest large {longest:4.1f} d | allocated {result.allocation_rate:.0%}")


report("fifo", simulate(jobs, SLOTS, fifo))
report("greedy", simulate(jobs, SLOTS, greedy))
report("backfill", simulate(jobs, SLOTS, backfill))
