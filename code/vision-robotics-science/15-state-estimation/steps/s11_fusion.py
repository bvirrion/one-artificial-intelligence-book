"""Sensor fusion at two rates: odometry and gyro every 0.1 s, a position fix every 1 s. One
EKF takes whatever it has; a missing rate sensor is replaced by a guess with a wide variance
(speed 1 +- 0.2 m/s, turn rate 0 +- 0.3 rad/s). Over 10 drives, each sensor removed in
turn."""
import numpy as np
from s01_sensors import DT, R_POS
from s07_ekf import V_SD, W_SD, robot


def fuse(speed, rate, fixes, odometry=True, gyro=True, fix_every=10):
    m, P, out = np.zeros(3), np.diag([0.01, 0.01, 0.05**2]), []
    var = np.diag([V_SD**2 if odometry else 0.2**2, W_SD**2 if gyro else 0.3**2])
    H, R = np.eye(2, 3), np.eye(2) * R_POS**2
    for k in range(len(speed)):
        v, w = speed[k] if odometry else 1.0, rate[k] if gyro else 0.0
        c, s = np.cos(m[2]), np.sin(m[2])
        J = np.array([[1, 0, -DT * v * s], [0, 1, DT * v * c], [0, 0, 1]])
        B = np.array([[DT * c, 0], [DT * s, 0], [0, DT]])
        m, P = m + DT * np.array([v * c, v * s, w]), J @ P @ J.T + B @ var @ B.T
        if fix_every and (k + 1) % fix_every == 0:
            K = P @ H.T @ np.linalg.inv(H @ P @ H.T + R)
            m, P = m + K @ (fixes[k] - H @ m), (np.eye(3) - K @ H) @ P
        out.append(m.copy())
    return np.array(out)


SETUPS = {"all three": {}, "no odometry": {"odometry": False}, "no gyro": {"gyro": False},
          "no fixes": {"fix_every": 0}, "fixes only": {"odometry": False, "gyro": False}}
for name, kw in SETUPS.items():
    errors = []
    for seed in range(10):
        truth, speed, rate, fixes = robot(seed)
        est = fuse(speed, rate, fixes, **kw)
        errors.append(np.linalg.norm(est[:, :2] - truth[:, :2], axis=1))
    errors = np.array(errors)
    print(f"{name:>12}: rms error {np.sqrt(np.mean(errors**2)):6.3f} m; "
          f"at 60 s, worst of 10 {errors[:, -1].max():6.3f} m")
