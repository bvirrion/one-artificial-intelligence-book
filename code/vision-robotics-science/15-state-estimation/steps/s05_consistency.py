"""Is the filter honest? Over 100 drives, how often the truth lies within the filter's 95 %
interval, and the normalised innovation squared (NIS): each surprise squared over the variance
the filter expected. For an honest filter its mean is 1 and 5 % of values pass 3.84, the
95 % point of a chi-squared with one degree of freedom. With a true wheel, then the worn
one."""
import numpy as np
from s01_sensors import DT, Q_SPEED, R_POS, drive


def audit(q_scale, runs=100, wear=1.05):
    """Coverage of the 95 % interval, mean NIS, share of NIS above 3.84, rms error."""
    covered, nis, errors = [], [], []
    for seed in range(runs):
        x, odometry, readings = drive(seed, wear)
        mean, var, q = 0.0, 0.1**2, q_scale * (Q_SPEED * DT) ** 2
        for k in range(len(x)):
            mean, var = mean + odometry[k] * DT, var + q
            nis.append((readings[k] - mean) ** 2 / (var + R_POS**2))
            gain = var / (var + R_POS**2)
            mean, var = mean + gain * (readings[k] - mean), (1 - gain) * var
            covered.append(abs(mean - x[k]) <= 1.96 * np.sqrt(var))
            errors.append(mean - x[k])
    nis = np.array(nis)
    rms = np.sqrt(np.mean(np.square(errors)))
    return np.mean(covered), nis.mean(), np.mean(nis > 3.84), rms


if __name__ == "__main__":
    for wear, name in ((1.0, "true wheel"), (1.05, "worn wheel")):
        cover, mean_nis, high, error = audit(1.0, wear=wear)
        print(f"{name}: 95 % intervals cover {cover:.1%}; rms error {error:.3f} m")
        print(f"            mean NIS {mean_nis:.3f}; above 3.84: {high:.1%}")
