"""Exercise 5: s07 with evaluations of 800 sums instead of 200, at the buffer of each."""
import math
import random

import _path  # noqa: F401
from lab.evalstats import z_for
from trainrun import curve, evaluate, run

K, LEVEL, TRIALS = 200, 0.80, 400
record = run(seed=1)
truth = dict(curve(record))
crossed = min(u for u, s in truth.items() if s >= LEVEL)
growth = max(truth[u + K] - truth[u] for u in truth if u + K in truth)
for n in (200, 800):
    se = math.sqrt(LEVEL * (1 - LEVEL) / n)
    for margin in (growth, growth + z_for(0.90) * se):
        rng, alerts = random.Random(7), []
        for _ in range(TRIALS):
            start = rng.randrange(25, K + 1, 25)
            alerts.append(next((u for u in range(start, max(truth) + 1, K)
                                if sum(evaluate(record, u, n, rng)) / n >= LEVEL - margin),
                               max(truth) + K))
        late = sum(a > crossed for a in alerts) / TRIALS
        false = sum(a + K < crossed for a in alerts) / TRIALS
        print(f"{n} sums, se {se:.4f}, margin {margin:.3f}: late {late:.1%}, false alarms {false:.1%}")
