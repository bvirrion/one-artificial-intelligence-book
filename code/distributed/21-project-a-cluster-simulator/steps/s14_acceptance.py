"""The acceptance tests, PASS or FAIL: the formula's limit; no failures and free saves cost nothing; doubling the
machines halves the job's mean time between stops; and a mutant that keeps its progress through a failure fails."""
import math
import statistics

from lab.clustersim import Job, Machines, exact_overhead, fixed, simulate
from s04_job import run
from s05_formula import MEAN


def z_score(runs, exact):
    return (statistics.mean(runs) - exact) / (statistics.stdev(runs) / math.sqrt(len(runs)))


exact = exact_overhead(2.0, 1 / 6, MEAN / 124, 1 / 3)
runs = [simulate(Machines(124, MEAN), Job(400.0, 1 / 6, 1 / 3), fixed(2.0), seed=s).overhead for s in range(400)]
z = z_score(runs, exact)
checks = {f"the formula's limit, |z| < 3 (z = {z:+.2f})": abs(z) < 3}
quiet = simulate(Machines(124, 1e18), Job(400.0, 0.0, 1 / 3), fixed(2.0))
checks["no failures and free saves: overhead 0"] = quiet.overhead == 0 and quiet.redone == 0
saving = simulate(Machines(124, 1e18), Job(400.0, 1 / 6, 1 / 3), fixed(2.0))
checks["no failures: the overhead is C / T"] = math.isclose(saving.overhead, (1 / 6) / 2.0)
between = {}
for n in (500, 1000):
    rs = [simulate(Machines(n, MEAN), Job(200.0, 1 / 6, 1 / 3), fixed(0.5), seed=s) for s in range(40)]
    between[n] = sum(r.wall - r.restarting for r in rs) / sum(r.stops for r in rs)
checks["twice the machines, half the time between stops (5 %)"] = abs(between[500] / between[1000] - 2) < 0.1
mutant = [run(1000, MEAN, 400.0, 1.0, 1 / 6, 1 / 3, seed=s, rollback=False) for s in range(40)]
z = z_score(mutant, exact_overhead(1.0, 1 / 6, MEAN / 1000, 1 / 3))
checks[f"the mutant that keeps its progress fails the formula (z = {z:.0f})"] = z < -3
for name, ok in checks.items():
    print(f"{'PASS' if ok else 'FAIL'}  {name}")
print(f"acceptance: {'PASS' if all(checks.values()) else 'FAIL'}")
