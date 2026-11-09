"""Hot spares. A failed machine takes 24 hours to repair. With no spare the job waits for it; with s spares, one takes
its place at once while it is repaired. 1,000 machines, 20 runs a point, at the interval of the formula's minimum."""
import statistics

from lab.clustersim import Job, Machines, fixed, simulate
from s05_formula import MEAN
from s06_young import RESTART, SAVE

print("spares   overhead   hours waiting a run   spare machine-hours a run")
for spares in (0, 8, 16, 24, 32):
    machines = Machines(1000, MEAN, spares=spares, repair=24.0)
    runs = [simulate(machines, Job(400.0, SAVE, RESTART), fixed(0.646), seed=s) for s in range(20)]
    wall, waiting = statistics.mean(r.wall for r in runs), statistics.mean(r.waiting for r in runs)
    print(f"{spares:6}   {statistics.mean(r.overhead for r in runs):8.3f}   {waiting:19.1f}   {spares * wall:25,.0f}")
