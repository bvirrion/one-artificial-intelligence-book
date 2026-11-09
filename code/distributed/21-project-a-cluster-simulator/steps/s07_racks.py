"""Stage 5: racks. Half of each machine's failures are failures of its whole rack of 16, which take all 16 at once.
Each machine fails as often as before; the job is stopped less often. 1,000 machines, 100 runs a point."""
import math
import statistics

from lab.clustersim import Job, Machines, fixed, simulate
from s05_formula import MEAN
from s06_young import RESTART, SAVE, measured

n, racks = 1000, {"rack": 16, "correlated": 0.5}
for name, mech in (("independent", {}), ("racks of 16", racks)):
    runs = [simulate(Machines(n, MEAN, **mech), Job(400.0, SAVE, RESTART), fixed(1.0), seed=s) for s in range(100)]
    rate = statistics.mean(100 * r.failures / r.wall for r in runs)
    between = statistics.mean((r.wall - r.restarting) / r.stops for r in runs)  # restarts absorb failures
    print(f"{name:12}: {rate:5.1f} machine failures per 100 h; the job is stopped every {between:5.2f} h")
mtbf = MEAN / n / (0.5 + 0.5 / 16)  # failures that stop the job: independent ones, plus one per rack failure
for name, period in (("Young with m / n", math.sqrt(2 * SAVE * MEAN / n)), ("Young with the job's MTBF",
                                                                             math.sqrt(2 * SAVE * mtbf))):
    print(f"{name:26} T = {period:5.3f} h: overhead {measured(n, period, **racks):.3f}")
best = min((measured(n, t, **racks), t) for t in (0.75, 0.9, 1.0, 1.1, 1.25, 1.5))
print(f"best of a sweep             T = {best[1]:5.3f} h: overhead {best[0]:.3f}")
