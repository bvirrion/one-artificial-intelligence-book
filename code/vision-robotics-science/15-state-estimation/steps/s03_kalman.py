"""The Kalman filter: the same predict and update when the belief is one Gaussian, carried by
its mean and variance. Predict adds the odometry's distance and its variance; update weighs
the reading by the Kalman gain."""
import numpy as np
from s01_sensors import DT, Q_SPEED, R_POS, drive, rms
from s02_grid import grid_filter


def kalman(odometry, readings, q=(Q_SPEED * DT) ** 2, r=R_POS**2):
    mean, var, means, variances = 0.0, 0.1**2, [], []
    for v, z in zip(odometry, readings, strict=True):
        mean, var = mean + v * DT, var + q                          # predict
        gain = var / (var + r)
        mean, var = mean + gain * (z - mean), (1 - gain) * var      # update
        means.append(mean)
        variances.append(var)
    return np.array(means), np.array(variances)


if __name__ == "__main__":
    x, odometry, readings = drive(0)
    means, variances = kalman(odometry, readings)
    grid_means, grid_sds = grid_filter(odometry, readings)
    print(f"Kalman filter: rms error {rms(means - x):.3f} m; sd after 60 s "
          f"{np.sqrt(variances[-1]):.3f} m; gain {variances[-1] / R_POS**2:.4f}")
    print(f"against the grid: means differ by at most "
          f"{np.abs(means - grid_means).max():.1e} m, "
          f"sds by {np.abs(np.sqrt(variances) - grid_sds).max():.1e} m")
