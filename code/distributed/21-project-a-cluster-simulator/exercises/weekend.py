"""Weekend problem: the policy frontier. On 1,000 machines, a local save takes 1 minute and one failure in five is
hard; the remote save takes C minutes, the checkpoint's size over the bandwidth to the store. For each C and each
failure model: one level at the formula's best interval, against two levels with each interval set by Young's rule
for the failures it covers. 40 runs a point with common random numbers; the difference has its standard error."""
import math
import statistics

from lab.clustersim import Job, Machines, exact_overhead, fixed, simulate, two_level

N, MEAN, LOCAL, RESTART, HARD = 1000, 1700.0, 1 / 60, 1 / 3, 0.2
MODELS = {"exponential": {}, "racks of 16": {"rack": 16, "correlated": 0.5}, "Weibull 0.7": {"shape": 0.7}}
REMOTE = (1, 2, 5, 10, 20, 40, 80)  # minutes


def intervals(save, mtbf=MEAN / N):
    """One level: the formula's best T. Two levels: local every sqrt(2 c M), remote every sqrt(2 C M / h)."""
    one = min((exact_overhead(t / 1000, save, mtbf, RESTART), t / 1000) for t in range(1, 5000))[1]
    local = math.sqrt(2 * LOCAL * mtbf)
    return one, local, max(1, round(math.sqrt(2 * save * mtbf / HARD) / local))


def point(model, minutes, seeds=range(40)):
    save = minutes / 60
    one, local, every = intervals(save)
    machines, job = Machines(N, MEAN, hard=HARD, **MODELS[model]), Job(200.0, save, RESTART, local=LOCAL)
    a = [simulate(machines, job, fixed(one), seed=s).overhead for s in seeds]
    b = [simulate(machines, job, two_level(local, every), seed=s).overhead for s in seeds]
    diff = [x - y for x, y in zip(a, b, strict=True)]
    return statistics.mean(a), statistics.mean(b), statistics.mean(diff), statistics.stdev(diff) / math.sqrt(len(diff))


if __name__ == "__main__":
    print("Part I: the intervals, in hours")
    for minutes in REMOTE:
        one, local, every = intervals(minutes / 60)
        print(f"  C = {minutes:2} min: one level T = {one:.3f}; two levels: local every {local:.3f},"
              f" one save in {every} remote, every {local * every:.3f}")
    print("Part II: overhead, one level against two levels; their difference (standard error)")
    for model in MODELS:
        for minutes in REMOTE:
            one, two, diff, se = point(model, minutes)
            print(f"  {model:12} C = {minutes:2} min: one {one:.3f}  two {two:.3f}  one - two {diff:+.3f} ({se:.3f})"
                  f"  z = {diff / se:+5.1f}")
