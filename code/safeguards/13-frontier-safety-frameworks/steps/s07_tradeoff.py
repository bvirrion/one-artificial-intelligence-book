import random

from trainrun import curve, evaluate, run

K, N, LEVEL, TRIALS = 200, 200, 0.80, 400
record = run(seed=1)
truth = dict(curve(record))
crossed = min(update for update, score in truth.items() if score >= LEVEL)
rng = random.Random(7)


def first_alert(margin):
    """The update of the first evaluation at or above the alert level, the schedule starting
    at a random checkpoint within the first interval."""
    start = rng.randrange(25, K + 1, 25)
    for update in range(start, max(truth) + 1, K):
        if sum(evaluate(record, update, N, rng)) / N >= LEVEL - margin:
            return update
    return max(truth) + K


print(f"threshold crossed at update {crossed}; an evaluation every {K} updates,"
      f" {TRIALS} schedules per margin")
for margin in [m / 20 for m in range(13)]:
    alerts = [first_alert(margin) for _ in range(TRIALS)]
    late = [a - crossed for a in alerts if a > crossed]
    early = sum(a + K < crossed for a in alerts)  # the next evaluation was still in time
    print(f"margin {margin:.2f}: late {len(late) / TRIALS:6.1%},"
          f" unseen {sum(late) / TRIALS:5.1f} updates on average,"
          f" false alarms {early / TRIALS:6.1%}")
