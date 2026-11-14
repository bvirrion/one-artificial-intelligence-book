"""Exercise 6: an alert from a forecast instead of a fixed margin: extend the line through the
last two evaluations to the next one, and alert if it reaches the threshold."""
import random

import _path  # noqa: F401
from trainrun import curve, evaluate, run

K, N, LEVEL, TRIALS = 200, 200, 0.80, 400
record = run(seed=1)
truth = dict(curve(record))
crossed = min(u for u, s in truth.items() if s >= LEVEL)
rng, alerts = random.Random(7), []
for _ in range(TRIALS):
    start, last, alert = rng.randrange(25, K + 1, 25), None, max(truth) + K
    for update in range(start, max(truth) + 1, K):
        score = sum(evaluate(record, update, N, rng)) / N
        if score >= LEVEL or (last is not None and 2 * score - last >= LEVEL):
            alert = update
            break
        last = score
    alerts.append(alert)
print(f"forecast alert: late {sum(a > crossed for a in alerts) / TRIALS:.1%},"
      f" false alarms {sum(a + K < crossed for a in alerts) / TRIALS:.1%}")
