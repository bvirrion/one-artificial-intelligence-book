"""A corridor 20 m long with a beacon in the middle that measures range, not side. The robot
starts at 7 m, waits 5 s, then drives left at 0.5 m/s for 10 s; its odometry errs by 10 % of
the speed, so it reads exactly zero at rest. A particle filter that starts from no idea at
all, and an EKF that starts from a guess of 11 +- 5 m."""
import numpy as np

DT, BEACON, RANGE_SD, V_ERR = 0.1, 10.0, 0.2, 0.1


def corridor(seed):
    rng = np.random.default_rng(seed)
    v = np.r_[np.zeros(50), np.full(100, -0.5)]
    x = 7.0 + np.cumsum(v * DT)
    ranges = np.abs(x - BEACON) + rng.normal(0, RANGE_SD, 150)
    return x, v * (1 + rng.normal(0, V_ERR, 150)), ranges


def systematic(weights, rng):
    """Indices of N particles drawn by one random offset and N evenly spaced pointers."""
    n = len(weights)
    pointers = (rng.random() + np.arange(n)) / n
    return np.searchsorted(np.cumsum(weights), pointers).clip(0, n - 1)


def particle_filter(odometry, ranges, n, seed=0, resample=True):
    rng = np.random.default_rng(seed)
    p, w, history = rng.uniform(0, 20, n), np.full(n, 1 / n), []
    for v, z in zip(odometry, ranges, strict=True):
        p = p + v * DT * (1 + rng.normal(0, V_ERR, n)) + rng.normal(0, 0.005, n)  # predict
        w = w * np.exp(-0.5 * ((z - np.abs(p - BEACON)) / RANGE_SD) ** 2)   # weigh
        w /= w.sum()
        history.append((p.copy(), w.copy()))
        if resample:
            p, w = p[systematic(w, rng)], np.full(n, 1 / n)
    return history


def ekf_1d(odometry, ranges, mean=11.0, var=25.0):
    for v, z in zip(odometry, ranges, strict=True):
        mean, var = mean + v * DT, var + (V_ERR * v * DT) ** 2 + 0.005**2
        h = np.sign(mean - BEACON)                                    # d|x - 10| / dx
        gain = var * h / (h * var * h + RANGE_SD**2)
        mean, var = mean + gain * (z - abs(mean - BEACON)), (1 - gain * h) * var
    return mean


if __name__ == "__main__":
    x, odometry, ranges = corridor(0)
    print(f"truth at 15 s: {x[-1]:.2f} m; the EKF says {ekf_1d(odometry, ranges):.2f} m")
    for n in (100, 1000, 10000):
        history = particle_filter(odometry, ranges, n)
        side = [float(w[p < BEACON].sum()) for p, w in (history[49], history[59])]
        p, w = history[-1]
        print(f"{n:6d} particles: true side's weight {side[0]:.2f} at 5 s, "
              f"{side[1]:.2f} at 6 s; at 15 s {p @ w:.2f} m")
