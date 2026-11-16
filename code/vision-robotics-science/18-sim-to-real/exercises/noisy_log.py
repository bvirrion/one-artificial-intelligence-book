"""Exercise 6: identification (with the lag) from a log whose angle and speed are read with
sensor noise, for 10 s and for 40 s of logging."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import identify  # noqa: E402
from robot import real  # noqa: E402

for n in (200, 800):
    states, torques = identify.record(real(), n=n)
    for angle_sd, speed_sd in ((0.0, 0.0), (0.002, 0.02), (0.01, 0.1)):
        rng = np.random.default_rng(0)
        noisy = states + rng.normal(0, 1, states.shape) * [angle_sd, speed_sd]
        found, _, r2 = identify.fit(noisy, torques, lag=True)
        print(f"{n * 0.05:3.0f} s, noise ({angle_sd}, {speed_sd}): R^2 {r2:.3f}; "
              + ", ".join(f"{k} {v:.3f}" for k, v in found._asdict().items() if k != "noise"))
