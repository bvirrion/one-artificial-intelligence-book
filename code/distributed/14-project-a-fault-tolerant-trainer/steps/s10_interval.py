import math
import random

C, M, WORK, RUNS = 10, 500, 100_000, 20


def overhead(interval, seed):
    """Run WORK steps with a checkpoint costing C every `interval`, and failures at mean spacing M."""
    rng = random.Random(seed)
    clock, done, next_failure = 0, 0, rng.expovariate(1 / M)
    while done < WORK:
        segment = min(interval, WORK - done)
        if clock + segment + C > next_failure:
            clock = next_failure
            next_failure = clock + rng.expovariate(1 / M)
            continue
        clock += segment + C
        done += segment
    return clock / WORK - 1


print(f"C = {C} steps, M = {M} steps, best interval sqrt(2CM) = {math.sqrt(2 * C * M):.0f}")
print("interval   measured   C/T + T/2M")
for interval in (10, 20, 50, 100, 200, 500, 1000):
    measured = sum(overhead(interval, s) for s in range(RUNS)) / RUNS
    print(f"{interval:8d} {measured:10.3f} {C / interval + interval / (2 * M):12.3f}")
