"""Ablation: remove each mechanism the text credits, and check that the number moves as the text says. 1,000
machines, 40 runs a point, common random numbers."""
import statistics

from lab.clustersim import Job, Machines, fixed, simulate, two_level
from s05_formula import MEAN
from s06_young import RESTART, SAVE

n, period, job = 1000, 0.646, Job(200.0, SAVE, RESTART, local=1 / 60)


def overhead(policy=None, cordon=None, **mech):
    machines = Machines(n, MEAN, **mech)
    return statistics.mean(simulate(machines, job, policy or fixed(period), seed=s, cordon=cordon).overhead
                           for s in range(40))


CLAIMS = [  # (what the text says, the overhead with the mechanism and without it, which should be lower)
    ("racks help because they stop the job less often", overhead(rack=16, correlated=0.5), overhead(), "with"),
    ("two levels win because most failures spare local storage", overhead(two_level(0.25, 6), hard=0.2),
     overhead(two_level(0.25, 6), hard=1.0), "with"),
    ("two levels lose when every failure is hard", overhead(two_level(0.25, 6), hard=1.0), overhead(hard=1.0),
     "without"),
    ("cordoning helps only when a machine is bad", overhead(cordon=2), overhead(), "same"),
    ("cordoning helps a cluster with a bad machine", overhead(cordon=2, bad=1, bad_factor=100.0),
     overhead(bad=1, bad_factor=100.0), "with"),
    ("with no spare, the wait comes from the long repair", overhead(spares=0, repair=24.0),
     overhead(spares=0, repair=1.0), "without"),
]
for claim, with_, without, lower in CLAIMS:
    holds = {"with": with_ < without, "without": without < with_, "same": abs(with_ - without) < 1e-9}[lower]
    print(f"{claim:58} with {with_:6.3f}  without {without:6.3f}  {'holds' if holds else 'FAILS'}")
