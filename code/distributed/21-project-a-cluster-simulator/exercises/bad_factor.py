"""Exercise 6: one machine fails f times as often as the others. The overhead with no cordon and with a cordon at the
second failure, 124 machines, 100 runs a point with common random numbers; the difference and its standard error."""
import math
import statistics

from lab.clustersim import Job, Machines, fixed, simulate


def overheads(factor, cordon):
    machines = Machines(124, 1700.0, bad=1, bad_factor=factor)
    job = Job(400.0, 1 / 6, 1 / 3)
    return [simulate(machines, job, fixed(2.028), seed=s, cordon=cordon).overhead for s in range(100)]


for factor in (1.0, 3.0, 10.0, 30.0, 100.0):
    never, cordon = overheads(factor, None), overheads(factor, 2)
    diff = [a - b for a, b in zip(never, cordon, strict=True)]
    print(f"f = {factor:5.0f}: never {statistics.mean(never):.3f}, cordon at 2 {statistics.mean(cordon):.3f},"
          f" gain {statistics.mean(diff):+.3f} ({statistics.stdev(diff) / math.sqrt(len(diff)):.3f})")
