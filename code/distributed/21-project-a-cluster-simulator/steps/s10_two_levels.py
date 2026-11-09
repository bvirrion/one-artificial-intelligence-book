"""Stage 8: two levels of checkpoint. A local save takes 1 minute and survives a failure that leaves the machine's
storage alive (a crash, a reset); a remote save takes 10 minutes and survives anything. One failure in five destroys
the machine. 1,000 machines, 100 runs a point."""
import statistics

from lab.clustersim import Job, Machines, fixed, simulate, two_level
from s05_formula import MEAN
from s06_young import RESTART, SAVE

machines, job = Machines(1000, MEAN, hard=0.2), Job(400.0, SAVE, RESTART, local=1 / 60)


def overhead(policy):
    return statistics.mean(simulate(machines, job, policy, seed=s).overhead for s in range(100))


every2 = overhead(fixed(2.0))
print(f"one level: remote every 2.000 h of work                  overhead {every2:.3f}")
one = min((overhead(fixed(t)), t) for t in (0.5, 0.6, 0.646, 0.75, 0.9))
print(f"one level: remote every {one[1]:.3f} h of work                  overhead {one[0]:.3f}")
two = min((overhead(two_level(t, k)), t, k) for t in (0.15, 0.2, 0.25, 0.3) for k in (2, 4, 6, 8))
print(f"two levels: local every {two[1]:.3f} h, every {two[2]}th save remote   overhead {two[0]:.3f}")
