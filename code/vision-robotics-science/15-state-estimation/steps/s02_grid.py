"""The Bayes filter on a grid of positions 2 cm apart: the belief is a histogram. Predict
moves it by the odometry's distance and blurs it by the odometry's noise; update multiplies
it by the likelihood of the reading and renormalises."""
import numpy as np
from s01_sensors import DT, Q_SPEED, R_POS, drive, rms

GRID = np.arange(-5.0, 70.0, 0.02)


def gaussian(z, mean, sd):
    return np.exp(-0.5 * ((z - mean) / sd) ** 2)


def grid_filter(odometry, readings):
    belief, means, sds = gaussian(GRID, 0.0, 0.1), [], []
    for v, z in zip(odometry, readings, strict=True):
        offsets = np.arange(-40, 41) * 0.02                       # moves of up to 0.8 m
        kernel = gaussian(offsets, v * DT, Q_SPEED * DT)
        belief = np.convolve(belief, kernel / kernel.sum(), mode="same")      # predict
        belief = belief * gaussian(GRID, z, R_POS)                           # update
        belief /= belief.sum()
        means.append(GRID @ belief)
        sds.append(np.sqrt(((GRID - means[-1]) ** 2) @ belief))
    return np.array(means), np.array(sds)


if __name__ == "__main__":
    x, odometry, readings = drive(0)
    means, sds = grid_filter(odometry, readings)
    print(f"grid of {len(GRID)} cells: rms error {rms(means - x):.3f} m; "
          f"belief sd after 60 s {sds[-1]:.3f} m")
