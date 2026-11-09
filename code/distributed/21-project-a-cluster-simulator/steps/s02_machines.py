"""Stage 2: machines that fail. Each of n machines draws its own exponential lifetime, from its own random stream;
a failed machine is replaced at once by a new one, whose lifetime starts then. Count the failures in a year."""
import random

from s01_events import Clock

YEAR = 365 * 24.0  # hours


def failures(n, mean, hours, seed=0):
    clock = Clock()
    rngs = [random.Random(seed * 1_000_003 + i) for i in range(n)]
    for i in range(n):
        clock.at(rngs[i].expovariate(1 / mean), "fail", i)
    count = 0
    while clock.heap and clock.heap[0][0] <= hours:
        _, i = clock.next()
        count += 1
        clock.at(clock.now + rngs[i].expovariate(1 / mean), "fail", i)
    return count


if __name__ == "__main__":
    mean = 1700.0  # hours: a machine fails about every 71 days (assumed; OPT's restarts give this order)
    for n in (124, 1000, 4000):
        got = [failures(n, mean, YEAR, seed) for seed in range(5)]
        print(f"{n:5} machines: {sum(got) / 5:8.1f} failures a year, expected {n * YEAR / mean:8.1f};",
              f"cluster MTBF {YEAR / (sum(got) / 5):6.3f} h, m / n = {mean / n:6.3f} h")
