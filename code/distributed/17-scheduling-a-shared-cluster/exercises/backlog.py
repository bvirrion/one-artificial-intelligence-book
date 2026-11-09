"""Exercise 2: under fifo and backfill, how the wait grows over the run, and the work still waiting at the end."""
from statistics import mean

from lab.schedsim import backfill, fifo, simulate, workload

SLOTS = 64
jobs = workload(seed=0, n=3000, slots=SLOTS, load=0.9)
end = jobs[-1].arrival
for name, policy in (("fifo", fifo), ("backfill", backfill)):
    r = simulate(jobs, SLOTS, policy)
    thirds = [mean(r.wait(j) for j in jobs[k * 1000:(k + 1) * 1000]) for k in range(3)]
    waiting = sum(j.size * j.runtime for j in jobs if r.start[j.id] > end)
    print(f"{name:<9} mean wait by third of the arrivals: " + ", ".join(f"{w:5.1f} h" for w in thirds)
          + f" | waiting at the last arrival: {waiting:5.0f} slot-h, {waiting / SLOTS:4.0f} h of the whole machine")
