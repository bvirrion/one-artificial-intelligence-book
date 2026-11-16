"""Exercise 4: the grid filter of s02 with cells of 2 cm, 10 cm, 25 cm and 50 cm against the
Kalman filter of s03 on the same drive: how far the means drift apart, and the error."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from s01_sensors import DT, Q_SPEED, R_POS, drive, rms  # noqa: E402
from s02_grid import gaussian  # noqa: E402
from s03_kalman import kalman  # noqa: E402

x, odometry, readings = drive(0)
exact, _ = kalman(odometry, readings)
for cell in (0.02, 0.1, 0.25, 0.5):
    grid = np.arange(-5.0, 70.0, cell)
    belief, means = gaussian(grid, 0.0, 0.1), []
    reach = int(np.ceil(0.8 / cell))
    for v, z in zip(odometry, readings, strict=True):
        kernel = gaussian(np.arange(-reach, reach + 1) * cell, v * DT, Q_SPEED * DT)
        belief = np.convolve(belief, kernel / kernel.sum(), mode="same") * gaussian(grid, z, R_POS)
        belief /= belief.sum()
        means.append(grid @ belief)
    means = np.array(means)
    print(f"cells of {cell * 100:4.0f} cm ({len(grid):5d}): rms error {rms(means - x):.3f} m; "
          f"largest gap to the Kalman mean {np.abs(means - exact).max():.3f} m")
