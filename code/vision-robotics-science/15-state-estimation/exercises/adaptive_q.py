"""Exercise 8: tune the process noise from the innovations alone, without the truth. On drives
100-199 (worn wheel), bisect the scale of q until the mean NIS is 1; then check the 95 %
coverage on drives 0-99, which the filter never saw."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from s01_sensors import DT, Q_SPEED, R_POS, drive  # noqa: E402


def run(scale, seeds):
    nis, covered = [], []
    for seed in seeds:
        x, odometry, readings = drive(seed)
        mean, var, q = 0.0, 0.1**2, scale * (Q_SPEED * DT) ** 2
        for k in range(len(x)):
            mean, var = mean + odometry[k] * DT, var + q
            nis.append((readings[k] - mean) ** 2 / (var + R_POS**2))
            gain = var / (var + R_POS**2)
            mean, var = mean + gain * (readings[k] - mean), (1 - gain) * var
            covered.append(abs(mean - x[k]) <= 1.96 * np.sqrt(var))
    return np.mean(nis), np.mean(covered)


low, high = -2.0, 2.0                                          # log10 of the scale
for _ in range(20):
    middle = (low + high) / 2
    low, high = (middle, high) if run(10**middle, range(100, 200))[0] > 1 else (low, middle)
scale = 10 ** ((low + high) / 2)
nis, cover = run(scale, range(100))
print(f"tuned scale {scale:.2f}: mean NIS on new drives {nis:.3f}, 95 % coverage {cover:.1%}")
print(f"untuned (scale 1): coverage {run(1.0, range(100))[1]:.1%}")
