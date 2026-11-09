"""Exercise 7: lifetimes of Weibull shape k at a fixed mean of 1,700 hours, 124 machines, all new at the start. The
overhead at Young's interval and the best multiple of it, 100 runs a point."""
import math
import statistics

from lab.clustersim import Job, Machines, fixed, simulate

n, mean, save, restart = 124, 1700.0, 1 / 6, 1 / 3
young = math.sqrt(2 * save * mean / n)
for shape in (0.5, 0.7, 1.0, 1.5):
    def overhead(factor, shape=shape):
        job = Job(400.0, save, restart)
        return statistics.mean(simulate(Machines(n, mean, shape=shape), job, fixed(young * factor), seed=s).overhead
                               for s in range(100))
    sweep = {f: overhead(f) for f in (0.4, 0.55, 0.7, 0.85, 1.0, 1.2, 1.5, 2.0, 2.5)}
    best = min(sweep, key=sweep.get)
    stops = statistics.mean(simulate(Machines(n, mean, shape=shape), Job(400.0, save, restart), fixed(young),
                                     seed=s).stops for s in range(100))
    print(f"shape {shape:3}: {stops:5.1f} stops a run at Young's T; overhead {sweep[1.0]:.3f};"
          f" best {best:.2f} x Young = {young * best:.3f} h, overhead {sweep[best]:.3f}")
