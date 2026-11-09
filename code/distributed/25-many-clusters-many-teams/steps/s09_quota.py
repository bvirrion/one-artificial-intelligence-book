"""A new file: quotas as slices of the cluster, one pool with no quotas, and quotas that lend idle slots."""
from lab.schedsim import greedy, simulate
from teams import QUOTA, SLOTS, borrow, hard, jobs

work = jobs(seed=1)
window = max(j.arrival for j in work)
held = hard(work, QUOTA)
for team, (w, idle) in held.items():
    print(f"hard quota, team {team} ({QUOTA[team]:2d} slots): mean wait {sum(w) / len(w):6.1f} h,"
          f" {idle / (QUOTA[team] * window):4.0%} of its slice idle")
for label, policy, preempt in (("one pool, no quotas", None, False), ("quotas that lend", borrow(QUOTA), True)):
    r = simulate(work, SLOTS, policy or greedy, preempt=preempt, window=window)
    per = {t: [r.wait(j) for j in work if j.team == t] for t in QUOTA}
    print(f"{label:19s}: mean wait " + ", ".join(f"{t} {sum(w) / len(w):5.1f} h" for t, w in per.items())
          + f"; busy {r.allocation_rate:.0%}, {r.stops} stops, {r.lost:.0f} slot-hours lost")
