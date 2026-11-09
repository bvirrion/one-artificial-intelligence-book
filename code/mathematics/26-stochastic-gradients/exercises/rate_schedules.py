import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))

from s01_full import best_loss, make_data  # noqa: E402
from s06_decreasing import sgd_schedule  # noqa: E402

x, y = make_data()
best = best_loss(x, y)
for p in (0.5, 1.0, 2.0):
    total = sum(0.1 / (1 + t / 100) ** p for t in range(8 * 3125))
    _, record = sgd_schedule(x, y, 32, lambda t, p=p: 0.1 / (1 + t / 100) ** p, 8, checkpoints=(1, 2, 4, 8))
    print(f"rate 0.1 / (1 + t/100)^{p}: sum of rates over 8 passes {total:8.1f}; excess after 1, 2, 4, 8 passes",
          "  ".join(f"{record[q] - best:.1e}" for q in (1, 2, 4, 8)))
