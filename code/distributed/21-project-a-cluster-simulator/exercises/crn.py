"""Exercise 4: is T = 0.75 h better than T = 0.5 h on 1,000 machines? The difference of mean overheads over 40 runs,
and its standard error, with the same seeds for both (common random numbers) and with different seeds. Then the row
of listing s05 whose z was +2.89, rerun with other seeds."""
import math
import statistics

from lab.clustersim import Job, Machines, exact_overhead, fixed, simulate


def overheads(period, seeds):
    return [simulate(Machines(1000, 1700.0), Job(200.0, 1 / 6, 1 / 3), fixed(period), seed=s).overhead for s in seeds]


a = overheads(0.5, range(40))
for name, seeds in (("same seeds     ", range(40)), ("different seeds", range(1000, 1040))):
    b = overheads(0.75, seeds)
    diff = [x - y for x, y in zip(a, b, strict=True)]
    se = statistics.stdev(diff) / math.sqrt(len(diff))
    print(f"{name}: T = 0.5 minus T = 0.75: {statistics.mean(diff):+.4f}, standard error {se:.4f},"
          f" z = {statistics.mean(diff) / se:+.1f}")
exact = exact_overhead(2.0, 1 / 6, 1.7, 1 / 3)
for seeds in (range(200), range(200, 400), range(400, 600)):
    runs = [simulate(Machines(1000, 1700.0), Job(400.0, 1 / 6, 1 / 3), fixed(2.0), seed=s).overhead for s in seeds]
    se = statistics.stdev(runs) / math.sqrt(len(runs))
    print(f"n = 1000, T = 2, seeds {seeds.start:3} to {seeds.stop - 1}: {statistics.mean(runs):.4f} ({se:.4f}),"
          f" formula {exact:.4f}, z = {(statistics.mean(runs) - exact) / se:+.2f}")
