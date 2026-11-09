import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))

import numpy as np  # noqa: E402
from s01_full import best_loss, gradient, loss, make_data  # noqa: E402
from s03_sgd import sgd  # noqa: E402

x, y = make_data()
small_x, small_y = x[:10_000], y[:10_000]
big_x, big_y = np.tile(small_x, (10, 1)), np.tile(small_y, 10)
for name, (a, b) in (("100,000 distinct", (x, y)), ("10,000 copied ten times", (big_x, big_y)),
                     ("10,000 once", (small_x, small_y))):
    best = best_loss(a, b)
    _, record = sgd(a, b, 32, 0.1, 1, checkpoints=(312 * 32 / len(b),))
    print(f"{name:>24}: SGD after 312 steps of 32, excess {next(iter(record.values())) - best:.1e}")
w_small, w_big = np.zeros(20), np.zeros(20)
for _ in range(10):
    w_small = w_small - 0.5 * gradient(small_x, small_y, w_small)
    w_big = w_big - 0.5 * gradient(big_x, big_y, w_big)
print(f"full gradient, 10 steps: largest difference between the two runs {np.abs(w_small - w_big).max():.1e}; "
      f"cost 10 x {len(small_y):,} against 10 x {len(big_y):,} example gradients")
print(f"loss on the copies at the end {loss(big_x, big_y, w_big):.4f}")
