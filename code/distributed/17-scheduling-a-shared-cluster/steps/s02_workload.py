"""A new file: the seeded job mix that the steps below share: sizes, runtimes and arrivals."""
from lab.schedsim import DAY, offered, quantile, workload

SLOTS = 64
jobs = workload(seed=0, n=3000, slots=SLOTS, load=0.9)
work = sum(j.size * j.runtime for j in jobs)
print(f"{len(jobs)} jobs over {jobs[-1].arrival / DAY:.1f} days, asking for {offered(jobs, SLOTS):.0%} of {SLOTS} "
      "slots")
print("slots   jobs   share of jobs   share of slot-hours")
for size in sorted({j.size for j in jobs}):
    some = [j for j in jobs if j.size == size]
    hours = sum(j.size * j.runtime for j in some)
    print(f"{size:>5} {len(some):>6} {len(some) / len(jobs):>15.1%} {hours / work:>21.1%}")
runs = [j.runtime for j in jobs]
print(f"runtime in hours: median {quantile(runs, 0.5):.1f}, mean {sum(runs) / len(runs):.1f}, "
      f"99th percentile {quantile(runs, 0.99):.0f}, longest {max(runs):.0f}")
