"""Exercise 4: hedged requests. Eight calls in parallel, as in s04; a call not back after
'after' seconds is sent again, and the first reply of the two is used. The p50, p95 and p99
of the slowest, and the extra calls sent."""
import math
import random


def call(rng):
    return 0.3 * math.exp(0.4 * rng.gauss(0, 1)) + (2.0 if rng.random() < 0.01 else 0.0)


def q(xs, p):
    return sorted(xs)[int(p * len(xs))]


for after in (None, 1.0, 0.6, 0.4):
    rng, extra, turns = random.Random(4), 0, []
    for _ in range(10_000):
        times = []
        for _ in range(8):
            t = call(rng)
            if after is not None and t > after:
                extra += 1
                t = min(t, after + call(rng))
            times.append(t)
        turns.append(max(times))
    print(f"hedge after {after!s:4}: p50 {q(turns, .5):.3f}, p95 {q(turns, .95):.3f},"
          f" p99 {q(turns, .99):.3f} s; extra calls {extra / 80_000:.3f} of all")
