"""Exercise 4: the share of two-decimal accuracies between 90 and 100% that some count of
right answers can print as, for a test of n items run on s seeds."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from paperchecks import counts  # noqa: E402

values = [v / 100 for v in range(9000, 10001)]  # 90.00 to 100.00
for items in (58, 300, 397, 1000, 10000):
    row = []
    for seeds in (1, 5):
        possible = sum(bool(counts(v, items, seeds)) for v in values)
        row.append(f"{seeds} seed(s) {100 * possible / len(values):5.1f}%")
    print(f"{items:>6} items: " + "   ".join(row))
