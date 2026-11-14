"""Exercise 2: s04 at four cadences. For each, the first evaluation at or above 0.80 (200 sums
each, drawn as in s04) and the updates the crossing went unseen."""
import random

import _path  # noqa: F401
from trainrun import curve, evaluate, run

N, LEVEL = 200, 0.80
record = run(seed=1)
truth = dict(curve(record))
crossed = min(u for u, s in truth.items() if s >= LEVEL)
print(f"true crossing: update {crossed}")
for k in (200, 100, 50, 25):
    rng = random.Random(4)
    seen = next(u for u in range(k, max(truth) + 1, k)
                if sum(evaluate(record, u, N, rng)) / N >= LEVEL)
    print(f"every {k:3} updates: {max(truth) // k:2} evaluations, seen at {seen},"
          f" unseen for {seen - crossed} updates")
