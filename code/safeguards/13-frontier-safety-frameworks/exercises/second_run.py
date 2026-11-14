"""Exercise 4: the same training with seed 2. Does the buffer sized on seed 1 still raise the
alert before the crossing?"""
import random

import _path  # noqa: F401
from trainrun import curve, evaluate, run

K, N, LEVEL, TRIALS = 200, 200, 0.80, 400
ALERT_ONE = 0.243  # the alert level s05 found on seed 1
for seed in (1, 2):
    record = run(seed=seed)
    truth = dict(curve(record))
    crossed = min(u for u, s in truth.items() if s >= LEVEL)
    growth = max(truth[u + K] - truth[u] for u in truth if u + K in truth)
    rng, alerts = random.Random(7), []
    for _ in range(TRIALS):
        start = rng.randrange(25, K + 1, 25)
        alerts.append(next((u for u in range(start, max(truth) + 1, K)
                            if sum(evaluate(record, u, N, rng)) / N >= ALERT_ONE), max(truth) + K))
    late = sum(a > crossed for a in alerts) / TRIALS
    false = sum(a + K < crossed for a in alerts) / TRIALS
    lead = sum(crossed - a for a in alerts) / TRIALS
    print(f"seed {seed}: crossing at {crossed}, growth per {K} updates {growth:.3f};"
          f" alert at {ALERT_ONE}: late {late:.1%}, false alarms {false:.1%},"
          f" {lead:.0f} updates early on average")
