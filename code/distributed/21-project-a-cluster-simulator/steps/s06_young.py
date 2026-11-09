"""Young's interval against the best interval: the minimum of the exact formula, and the best of a sweep of the
simulator, 100 runs a point with common random numbers. C = 10 minutes, R = 20 minutes."""
import math
import statistics

from lab.clustersim import Job, Machines, exact_overhead, fixed, simulate
from s05_formula import MEAN

SAVE, RESTART = 1 / 6, 1 / 3


def measured(n, period, seeds=range(100), work=400.0, **mechanisms):
    machines = Machines(n, MEAN, **mechanisms)
    return statistics.mean(simulate(machines, Job(work, SAVE, RESTART), fixed(period), seed=s).overhead for s in seeds)


if __name__ == "__main__":
    print("    n   M (h)   Young T*  its overhead   best T (formula)  overhead   best T (simulated)  overhead")
    for n in (124, 1000, 4000):
        mtbf = MEAN / n
        young = math.sqrt(2 * SAVE * mtbf)
        grid = [young * f for f in (0.5, 0.7, 0.85, 1.0, 1.2, 1.4, 2.0)]
        best_f = min((exact_overhead(t / 1000, SAVE, mtbf, RESTART), t / 1000) for t in range(1, 20_000))
        best_s = min((measured(n, t, work=100.0 if n == 4000 else 400.0), t) for t in grid)
        print(f"{n:5} {mtbf:7.3f}   {young:8.3f}  {exact_overhead(young, SAVE, mtbf, RESTART):12.3f}"
              f"   {best_f[1]:16.3f}  {best_f[0]:8.3f}   {best_s[1]:18.3f}  {best_s[0]:8.3f}")
