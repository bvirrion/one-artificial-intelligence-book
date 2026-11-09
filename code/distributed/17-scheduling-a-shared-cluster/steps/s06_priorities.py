"""A new file: strict priority, a stream of high-priority jobs and one large job below them; then priority with age."""
from dataclasses import replace
from functools import partial
from statistics import mean

from lab.schedsim import DAY, Job, backfill, priority, simulate, workload

SLOTS, DEADLINE = 64, 30 * DAY
prod = [replace(j, priority=1, id=f"prod{j.id}") for j in workload(
    seed=0, n=4000, slots=SLOTS, load=0.98, teams=("prod",), sizes={1: 0.5, 2: 0.2, 4: 0.2, 8: 0.1})]
big = Job("big", 32, 12.0, team="research", arrival=2 * DAY)  # half the machine for 12 hours, priority 0
jobs = sorted(prod + [big], key=lambda j: j.arrival)
print(f"{len(prod)} prod jobs over {prod[-1].arrival / DAY:.1f} days at priority 1; one job of 32 slots at priority 0")


def show(name, result):
    waits = mean(result.wait(j) for j in prod if j.id in result.start)
    started = f"started on day {result.start['big'] / DAY:.1f}" if "big" in result.start else "still waiting on day 30"
    print(f"{name:<26} big job {started}; prod mean wait {waits:.1f} h")


show("strict priority", simulate(jobs, SLOTS, priority, until=DEADLINE))
show("... with backfill", simulate(jobs, SLOTS, partial(priority, then=backfill), until=DEADLINE))

MAX_AGE = 7 * DAY  # Slurm's PriorityMaxAge default: the age factor grows from 0 to 1 over a week of waiting


def aged(queue, free, now=0.0, running=(), usage=None):
    """Priority plus an age factor of weight 2: a job that has waited 3.5 days counts as much as a prod job."""
    def key(j):
        return (-(j.priority + 2 * min(1.0, (now - j.arrival) / MAX_AGE)), j.arrival)
    return backfill(queue, free, now, running, usage, key=key)


show("priority, age, backfill", simulate(jobs, SLOTS, aged, until=DEADLINE))
