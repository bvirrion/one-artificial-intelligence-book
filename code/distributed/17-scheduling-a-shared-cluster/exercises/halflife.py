"""Exercise 3: the fair-share step with the usage half-life from one hour to a month."""
from statistics import mean

from lab.schedsim import DAY, fair_share, simulate, workload

SLOTS, SHARES = 64, {"a": 50, "b": 30, "c": 20}
jobs = workload(seed=0, n=3000, slots=SLOTS, load=1.0, teams=("a", "b", "c", "c", "c", "c"))
for label, hours in (("1 h", 1), ("1 d", DAY), ("7 d", 7 * DAY), ("30 d", 30 * DAY)):
    r = simulate(jobs, SLOTS, fair_share(SHARES), halflife=hours)
    print(f"half-life {label:>4}: " + ", ".join(
        f"{t} {mean(r.wait(j) for j in jobs if j.team == t):5.1f} h" for t in SHARES))
