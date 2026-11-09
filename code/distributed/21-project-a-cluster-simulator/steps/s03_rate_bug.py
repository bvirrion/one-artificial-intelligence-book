"""Stage 2, done wrong: the cluster as one machine. One lifetime at a time, drawn at the mean of one machine, as if
the cluster failed as often as any of its machines."""
import random

from s01_events import Clock
from s02_machines import YEAR


def failures(n, mean, hours, seed=0):
    clock, rng = Clock(), random.Random(seed)
    clock.at(rng.expovariate(1 / mean), "fail")  # the bug: 1 / mean is one machine's rate, not n machines'
    count = 0
    while clock.heap and clock.heap[0][0] <= hours:
        clock.next()
        count += 1
        clock.at(clock.now + rng.expovariate(1 / mean), "fail")
    return count


if __name__ == "__main__":
    for n in (124, 1000, 4000):
        got = sum(failures(n, 1700.0, YEAR, seed) for seed in range(5)) / 5
        print(f"{n:5} machines: {got:5.1f} failures a year; cluster MTBF {YEAR / got:7.1f} h")
