"""A new file: three teams with shares of 50, 30 and 20 per cent, the third submitting most of the work."""
from statistics import mean

from lab.schedsim import DAY, backfill, fair_share, simulate, workload

SLOTS, SHARES = 64, {"a": 50, "b": 30, "c": 20}
jobs = workload(seed=0, n=3000, slots=SLOTS, load=1.0, teams=("a", "b", "c", "c", "c", "c"))
end = jobs[-1].arrival
asked = {t: sum(j.size * j.runtime for j in jobs if j.team == t) for t in SHARES}
print("asked for: " + ", ".join(f"{t} {v / sum(asked.values()):.0%}" for t, v in asked.items()))


def show(name, result):
    """Each team's share of the slot-hours used before the last arrival, and its mean wait."""
    used = {t: 0.0 for t in SHARES}
    for j in jobs:
        if j.id in result.start:
            used[j.team] += j.size * max(0.0, min(result.end.get(j.id, end), end) - min(result.start[j.id], end))
    waits = {t: mean(result.wait(j) for j in jobs if j.team == t) for t in SHARES}
    print(f"{name:<11}" + " | ".join(f"{t}: used {used[t] / sum(used.values()):4.0%}, wait {waits[t]:5.1f} h"
                                     for t in SHARES))


show("backfill", simulate(jobs, SLOTS, backfill))
for days in (7, 1):
    show(f"fair, {days} d", simulate(jobs, SLOTS, fair_share(SHARES), halflife=days * DAY))
