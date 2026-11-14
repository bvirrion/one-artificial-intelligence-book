"""Chart data for ch. 13 (s07): late detection and false alarms against the margin.
tradeoff.csv: margin, late (share of schedules whose first alert comes after the crossing),
unseen (updates past the crossing before the alert, on average), false (share of alerts more
than one interval early). The same simulation as s07, on a finer grid of margins."""
import csv
import random
from pathlib import Path

import _path  # noqa: F401
from trainrun import curve, evaluate, run

OUT = Path(__file__).resolve().parents[4] / "figdata/safeguards/13-frontier-safety-frameworks"
K, N, LEVEL, TRIALS = 200, 200, 0.80, 400


def main():
    record = run(seed=1)
    truth = dict(curve(record))
    crossed = min(u for u, s in truth.items() if s >= LEVEL)
    rng = random.Random(7)

    def first_alert(margin):
        start = rng.randrange(25, K + 1, 25)
        for update in range(start, max(truth) + 1, K):
            if sum(evaluate(record, update, N, rng)) / N >= LEVEL - margin:
                return update
        return max(truth) + K

    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "tradeoff.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["margin", "late", "unseen", "false"])
        for margin in [m / 40 for m in range(27)]:
            alerts = [first_alert(margin) for _ in range(TRIALS)]
            late = [a - crossed for a in alerts if a > crossed]
            w.writerow([f"{margin:.3f}", f"{len(late) / TRIALS:.4f}", f"{sum(late) / TRIALS:.2f}",
                        f"{sum(a + K < crossed for a in alerts) / TRIALS:.4f}"])


if __name__ == "__main__":
    main()
