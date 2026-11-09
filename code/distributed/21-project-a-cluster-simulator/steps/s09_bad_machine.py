"""Stage 7: a machine that keeps failing. Machine 0 of 124 fails a hundred times as often as the others, about every
17 hours. Never cordon it, or cordon a machine at its second or third failure and replace it with an ordinary one.
100 runs each, at the interval of the formula's minimum."""
import statistics

from lab.clustersim import Job, Machines, fixed, simulate
from s05_formula import MEAN
from s06_young import RESTART, SAVE

n, period = 124, 2.028
print("machines   cordon at    overhead   stops a run   cordoned a run   lost machine-hours a run")
for bad in (0, 1):
    for cordon in (None, 2, 3):
        machines = Machines(n, MEAN, bad=bad, bad_factor=100.0)
        runs = [simulate(machines, Job(400.0, SAVE, RESTART), fixed(period), seed=s, cordon=cordon) for s in range(100)]
        lost = statistics.mean(n * (r.wall - r.work) for r in runs)
        overhead, stops = statistics.mean(r.overhead for r in runs), statistics.mean(r.stops for r in runs)
        cordoned = statistics.mean(r.cordoned for r in runs)
        print(f"{'one bad' if bad else 'all good':8}   {cordon or 'never':>9}   {overhead:8.3f}   {stops:11.1f}",
              f"  {cordoned:14.2f}   {lost:24,.0f}")
