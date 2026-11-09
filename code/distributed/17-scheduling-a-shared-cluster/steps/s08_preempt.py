"""A new file: a quarter of the jobs at priority 1, which may stop jobs at priority 0; the stopped jobs never save."""
from dataclasses import replace
from functools import partial
from statistics import mean

from lab.schedsim import backfill, priority, simulate, workload

SLOTS = 64
jobs = [replace(j, priority=int(j.team == "prod")) for j in workload(
    seed=0, n=3000, slots=SLOTS, load=0.9, teams=("prod", "res", "res", "res"))]
policy = partial(priority, then=backfill)


def show(name, result):
    waits = {t: mean(result.wait(j) for j in jobs if j.team == t) for t in ("prod", "res")}
    print(f"{name:<15} allocated {result.allocation_rate:.0%}, useful {result.utilisation:.0%}, "
          f"lost {result.lost:6.0f} slot-h in {result.stops:3} stops | wait prod {waits['prod']:4.1f} h, "
          f"res {waits['res']:5.1f} h")


show("no preemption", simulate(jobs, SLOTS, policy))
show("preemption", simulate(jobs, SLOTS, policy, preempt=True))
