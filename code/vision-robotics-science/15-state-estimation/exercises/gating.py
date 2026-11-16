"""Exercise 5: one reading in fifty is a glitch 5 m off. The Kalman filter of s03 as it is,
and with a gate that ignores a reading whose NIS exceeds 6.63 (the 99 % point of a
chi-squared with one degree of freedom). Over 100 drives with the true wheel."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from s01_sensors import DT, Q_SPEED, R_POS, drive  # noqa: E402

for gate in (None, 6.63):
    errors, rejected, glitches = [], 0, 0
    for seed in range(100):
        x, odometry, readings = drive(seed, wear=1.0)
        glitch = np.random.default_rng(1000 + seed).random(len(x)) < 0.02
        readings = readings + 5.0 * glitch
        glitches += int(glitch.sum())
        mean, var = 0.0, 0.1**2
        for k in range(len(x)):
            mean, var = mean + odometry[k] * DT, var + (Q_SPEED * DT) ** 2
            nis = (readings[k] - mean) ** 2 / (var + R_POS**2)
            if gate and nis > gate:
                rejected += 1
                errors.append(mean - x[k])
                continue
            gain = var / (var + R_POS**2)
            mean, var = mean + gain * (readings[k] - mean), (1 - gain) * var
            errors.append(mean - x[k])
    print(f"gate {gate}: rms error {np.sqrt(np.mean(np.square(errors))):.3f} m; "
          f"{rejected} readings rejected, {glitches} glitches in all")
