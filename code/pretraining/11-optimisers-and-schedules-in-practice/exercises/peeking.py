"""Exercise 8: the protocol with peeking. Two arms with no true difference; paired differences drawn from a normal
law with the measured spread. A tester who adds a seed at a time and stops at the first interval that excludes 0
declares a winner far more often than 5 %; a tester who fixes the seeds in advance does not."""
import random
import statistics

T95 = (12.71, 4.30, 3.18, 2.78, 2.57, 2.45, 2.36, 2.31, 2.26, 2.23)
SD = 0.006  # the spread of a paired difference, about as measured
TRIALS = 20000


def excludes_zero(d):
    n = len(d)
    mean, se = statistics.mean(d), statistics.stdev(d) / n ** 0.5
    return abs(mean) > T95[min(n - 1, 10) - 1] * se


rng = random.Random(0)
for max_seeds in (5, 10, 20):
    fixed = peeking = 0
    for _ in range(TRIALS):
        d = [rng.gauss(0, SD) for _ in range(max_seeds)]
        fixed += excludes_zero(d)
        peeking += any(excludes_zero(d[:n]) for n in range(3, max_seeds + 1))
    print(f"up to {max_seeds:2d} seeds: false wins, seeds fixed in advance {fixed / TRIALS:.3f}, "
          f"stopping at the first exclusion {peeking / TRIALS:.3f}")
