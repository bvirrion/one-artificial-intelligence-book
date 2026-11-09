import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))

import numpy as np  # noqa: E402

rng = np.random.default_rng(24)
h, s = 1.0, 1.0
for eta in (0.01, 0.1, 0.5, 1.0, 1.5):
    e, values = 0.0, []
    for t in range(200_000):
        e = (1 - eta * h) * e - eta * h * s * rng.normal()
        if t >= 1_000:
            values.append(e * e)
    print(f"eta h = {eta * h:<4}: mean e^2 {np.mean(values):.4f}   "
          f"eta h s^2 / (2 - eta h) = {eta * h * s * s / (2 - eta * h):.4f}   "
          f"small-rate eta h s^2 / 2 = {eta * h * s * s / 2:.4f}")
