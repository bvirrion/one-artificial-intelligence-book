"""A thousand examples and a target far below the floor: the full gradient wins."""
import numpy as np
from s01_full import best_loss, gradient, loss, make_data
from s06_decreasing import sgd_schedule

x, y = make_data(n=1_000)
best = best_loss(x, y)
curvatures = np.linalg.eigvalsh(2 * x.T @ x / len(y))
w, passes = np.zeros(x.shape[1]), 0
while loss(x, y, w) - best >= 1e-8:
    w, passes = w - 2 / (curvatures[0] + curvatures[-1]) * gradient(x, y, w), passes + 1
print(f"full gradient: excess below 1e-8 after {passes} passes")
for name, rate_at in (("constant 0.1", lambda t: 0.1), ("constant 0.01", lambda t: 0.01),
                      ("0.1 / (1 + t / 31)", lambda t: 0.1 / (1 + t / 31))):
    _, record = sgd_schedule(x, y, 32, rate_at, 1000, checkpoints=(10, 100, 1000))
    print(f"SGD, B = 32, {name:>18}: excess after 10, 100, 1000 passes:",
          "  ".join(f"{record[p] - best:.1e}" for p in (10, 100, 1000)))
