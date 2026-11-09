"""Data stored sorted by the target, read in order without shuffling."""
import numpy as np
from s01_full import best_loss, make_data
from s03_sgd import sgd

x, y = make_data()
order = np.argsort(y)
x, y = x[order], y[order]
best = best_loss(x, y)
print(f"|w_best| = {np.linalg.norm(np.linalg.lstsq(x, y, rcond=None)[0]):.2f}; mean |y| {np.abs(y).mean():.2f}, "
      f"over the 10,000 examples before halfway {np.abs(y[40_000:50_000]).mean():.2f}")
for shuffle in (True, False):
    _, record = sgd(x, y, batch=32, rate=0.03, passes=1, checkpoints=(0.25, 0.5, 0.75, 1), shuffle=shuffle)
    half, _ = sgd(x, y, batch=32, rate=0.03, passes=0.5, shuffle=shuffle)
    print(f"shuffle={shuffle!s:>5}: |w| halfway {np.linalg.norm(half):.2f}; excess after 1/4, 1/2, 3/4, 1 pass:",
          "  ".join(f"{v - best:.3g}" for v in record.values()))
