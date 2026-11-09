"""Exercise 5: racks of k machines, half of each machine's failures being its rack's. The job's mean time between
stops, Young's interval with it, and the best interval of a sweep; 1,000 machines, 40 runs a point."""
import math
import statistics

from lab.clustersim import Job, Machines, fixed, simulate

n, mean, save, restart = 1000, 1700.0, 1 / 6, 1 / 3


def runs(k, period):
    mech = {"rack": k, "correlated": 0.5} if k > 1 else {}
    job = Job(200.0, save, restart)
    return [simulate(Machines(n, mean, **mech), job, fixed(period), seed=s) for s in range(40)]


for k in (1, 8, 16, 32, 64):
    rs = runs(k, 0.646)
    between = sum(r.wall - r.restarting for r in rs) / sum(r.stops for r in rs)
    young = math.sqrt(2 * save * between)
    sweep = {t: statistics.mean(r.overhead for r in runs(k, t)) for t in (0.646, young, 1.5 * young)}
    best = min(sweep, key=sweep.get)
    print(f"racks of {k:2}: stopped every {between:5.2f} h; Young with it T = {young:5.3f} h, overhead"
          f" {sweep[young]:.3f}; at 0.646 h {sweep[0.646]:.3f}; best of the three T = {best:.3f} h")
