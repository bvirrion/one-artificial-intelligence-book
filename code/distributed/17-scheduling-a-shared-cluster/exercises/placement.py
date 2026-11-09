"""Exercise 6: first fit, best fit and spread over 20 seeded workloads, nodes of 8: the wait of large jobs."""
from statistics import mean, stdev

from lab.schedsim import backfill, simulate, workload

SLOTS, NODE = 64, 8
waits = {"first": [], "best": [], "spread": []}
for seed in range(20):
    jobs = workload(seed=seed, n=2000, slots=SLOTS, load=0.9)
    for fit in waits:
        r = simulate(jobs, SLOTS, backfill, node=NODE, fit=fit)
        waits[fit].append(mean(r.wait(j) for j in jobs if j.size >= 16))
for fit, w in waits.items():
    d = [a - b for a, b in zip(w, waits["first"], strict=True)]
    worse = sum(x > 0 for x in d)
    against = f", against first fit {mean(d):+5.1f} +- {stdev(d) / len(d) ** 0.5:.1f} h, worse in {worse} of 20"
    print(f"{fit:<6} 16-32 wait {mean(w):5.1f} h" + ("" if fit == "first" else against))
