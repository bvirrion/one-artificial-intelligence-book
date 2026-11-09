"""A new file: a synthetic team log over a quarter. Of the ideas a team tries, one in five lowers the final loss by
0.04; one in four lowers it by 0.04 early in training only, and not at the end. A run of h hours sees mostly the early
effect when h is small: it measures final + (early - final) * exp(-h / 2), with noise of standard deviation
0.08 / sqrt(h). The team has 40 run-hours a week and claims a win when an idea's mean beats 0.03; each claim waits
for a full-scale check that takes a week, one at a time, and tells the truth; checks still queued at the end of
the quarter do not count. Means over 20 quarters; the day of the first confirmed win is their median."""
import random
from math import exp, sqrt

WEEKS, HOURS, CHECK = 13, 40, 7.0


def quarter(seed, hours, seeds, bar=0.03):
    rng = random.Random(seed)
    runs, claims, checked, true = 0, 0, 0.0, []  # checked: the day the check queue is free again
    clock = 0.0
    while clock + 7 * hours * seeds / HOURS <= 7 * WEEKS:
        u = rng.random()
        final, early = (0.04, 0.04) if u < 0.2 else (0.0, 0.04) if u < 0.45 else (0.0, 0.0)
        seen = final + (early - final) * exp(-hours / 2)
        measured = sum(seen + rng.gauss(0, 0.08 / sqrt(hours)) for _ in range(seeds)) / seeds
        runs, clock = runs + seeds, clock + 7 * hours * seeds / HOURS
        if measured > bar:
            claims, checked = claims + 1, max(checked, clock) + CHECK
            if final and checked <= 7 * WEEKS:
                true.append(checked)
    return runs / WEEKS, claims, len(true), true[0] if true else None


if __name__ == "__main__":
    for label, hours, seeds in (("many short runs", 1, 1), ("fewer, longer, repeated", 4, 3)):
        rows = [quarter(seed, hours, seeds) for seed in range(1, 21)]
        runs, claims, true = (sum(r[i] for r in rows) / len(rows) for i in range(3))
        first = sorted(r[3] if r[3] is not None else 999 for r in rows)[len(rows) // 2]
        print(f"{label:23s}: {runs:4.1f} runs a week, {claims:5.1f} claimed, {true:3.1f} confirmed,"
              f" the first on day {first:4.1f}")
