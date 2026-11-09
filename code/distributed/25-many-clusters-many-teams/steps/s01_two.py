"""A new file: two clusters of 64 slots, each with its own queue and lab.schedsim's greedy policy. East is asked for
120 per cent of its slots, west for 50 per cent."""
from lab.schedsim import Job, greedy, quantile, simulate
from sites import SLOTS, jobs

work = jobs(seed=1)
for site in ("east", "west"):
    mine = [Job(j.id, j.size, j.runtime, arrival=j.arrival) for j in work if j.home == site]
    result = simulate(mine, SLOTS[site], greedy)
    w = [result.wait(j) for j in mine]
    print(f"{site}: {len(mine)} jobs, mean wait {sum(w) / len(w):5.1f} h, 90th percentile {quantile(w, 0.9):5.1f} h,"
          f" busy {result.allocation_rate:.0%}")
