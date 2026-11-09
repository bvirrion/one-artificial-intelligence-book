"""Simulated: three jobs on four slots under first come, first served, the policy of the stand-in's queue."""
from lab.schedsim import Job, simulate

jobs = [Job("a", size=3, runtime=60, arrival=0), Job("b", size=4, runtime=30, arrival=1),
        Job("c", size=1, runtime=10, arrival=2)]
result = simulate(jobs, slots=4)
print(f"{'job':>4} {'slots':>5} {'arrives':>8} {'starts':>7} {'ends':>5} {'waits':>6}")
for job in jobs:
    print(f"{job.id:>4} {job.size:>5} {job.arrival:>7}s {result.start[job.id]:>6}s {result.end[job.id]:>4}s"
          f" {result.wait(job):>5}s")
idle = sum(4 - sum(j.size for j in jobs if result.start[j.id] <= t < result.end[j.id]) for t in range(100))
print(f"slot-seconds idle in the first 100 s: {idle} of 400")
