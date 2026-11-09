"""Exercise 7: conservative backfill, where every waiting job holds a reservation, against EASY, on one pool."""
from statistics import mean

from lab.schedsim import DAY, backfill, simulate, workload


def conservative(queue, free, now=0.0, running=(), usage=None):
    """In queue order, each job takes the earliest time at which it fits for its whole limit, without moving the
    reservation of any job before it; the jobs whose time is now start."""
    steps = {now: free.total}  # the free slots as a step function of time: breakpoint -> change
    for r in dict(running).values():
        t = r.ends_by if r.leaving is None else r.leaving
        steps[max(t, now)] = steps.get(max(t, now), 0) + r.job.size
    out = []
    for job in queue:
        times = sorted(steps)
        level, levels = 0, []
        for t in times:
            level += steps[t]
            levels.append((t, level))
        for i, (t, _) in enumerate(levels):
            if all(lv >= job.size for s, lv in levels[i:] if s < t + job.limit) and levels[i][1] >= job.size:
                break
        steps[t] = steps.get(t, 0) - job.size
        steps[t + job.limit] = steps.get(t + job.limit, 0) + job.size
        if t == now:
            out.append(job)
    return out


SLOTS = 64
jobs = workload(seed=0, n=3000, slots=SLOTS, load=0.9)
for name, policy in (("EASY", backfill), ("conservative", conservative)):
    r = simulate(jobs, SLOTS, policy)
    large = [r.wait(j) for j in jobs if j.size >= 16]
    print(f"{name:<13} mean wait {mean(r.wait(j) for j in jobs):5.1f} h, 1 slot "
          f"{mean(r.wait(j) for j in jobs if j.size == 1):5.1f} h, 16-32 {mean(large):5.1f} h, "
          f"longest 16-32 {max(large) / DAY:4.1f} d")
