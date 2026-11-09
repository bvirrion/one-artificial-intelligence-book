"""Change s08: the stopped jobs save, every Young's interval, and then also when told to stop, within a grace period."""
from dataclasses import replace
from functools import partial
from math import sqrt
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


first = simulate(jobs, SLOTS, policy, preempt=True)
show("never saves", first)
M, C = first.ran["res"] / first.stops, 0.05  # hours a res job runs between stops; a save takes 3 minutes
tau = sqrt(2 * C * M)
print(f"res jobs run {M:.1f} h between stops; a save of {C * 60:.0f} min gives Young's interval {tau:.2f} h")
saving = [replace(j, every=tau, save=C, useful=1 - C / tau) if j.team == "res" else j for j in jobs]  # only res stops
show("saves every tau", simulate(saving, SLOTS, policy, preempt=True))
show("... and on stop", simulate(saving, SLOTS, policy, preempt=True, grace=0.1))
