"""A robot that turns: a unicycle driving at about 1 m/s and changing its turn rate every
10 s. It measures its speed (odometry) and turn rate (gyro), and gets position fixes. The
linear constant-velocity filter of s04 against the extended Kalman filter, which predicts
with the unicycle model and its Jacobian."""
import numpy as np
from s01_sensors import DT, R_POS, rms
from s04_constant_velocity import G

V_SD, W_SD = 0.1, 0.05


def robot(seed, steps=600):
    """True (x, y, heading), odometry speed, gyro rate and position fixes."""
    rng = np.random.default_rng(seed)
    turn = np.repeat(rng.choice([-0.3, 0.0, 0.3], steps // 100 + 1), 100)[:steps]
    v = 1.0 + 0.2 * np.sin(np.arange(steps) * DT / 3)
    states, s = [], np.zeros(3)
    for k in range(steps):
        s = s + DT * np.array([v[k] * np.cos(s[2]), v[k] * np.sin(s[2]), turn[k]])
        states.append(s)
    states = np.array(states)
    return (states, v + rng.normal(0, V_SD, steps), turn + rng.normal(0, W_SD, steps),
            states[:, :2] + rng.normal(0, R_POS, (steps, 2)))


def ekf(speed, rate, fixes, m0=(0.0, 0.0, 0.0), heading_sd=0.05):
    m, P, out = np.array(m0, float), np.diag([0.01, 0.01, heading_sd**2]), []
    H, R = np.eye(2, 3), np.eye(2) * R_POS**2
    for v, w, z in zip(speed, rate, fixes, strict=True):
        c, s = np.cos(m[2]), np.sin(m[2])
        J = np.array([[1, 0, -DT * v * s], [0, 1, DT * v * c], [0, 0, 1]])  # d f / d state
        B = np.array([[DT * c, 0], [DT * s, 0], [0, DT]])                     # d f / d (v, w)
        m = m + DT * np.array([v * c, v * s, w])
        P = J @ P @ J.T + B @ np.diag([V_SD**2, W_SD**2]) @ B.T
        K = P @ H.T @ np.linalg.inv(H @ P @ H.T + R)
        m, P = m + K @ (z - H @ m), (np.eye(3) - K @ H) @ P
        out.append((m.copy(), P.copy()))
    return out


def cv_xy(fixes, accel_sd=0.5):
    """s04's constant-velocity filter on x and y separately (one axis at a time)."""
    F, Q = np.array([[1.0, DT], [0.0, 1.0]]), G @ G.T * accel_sd**2
    out = []
    for axis in range(2):
        m, P, est = np.array([0.0, 0.0]), np.diag([0.01, 1.0]), []
        for z in fixes[:, axis]:
            m, P = F @ m, F @ P @ F.T + Q
            K = P[:, 0] / (P[0, 0] + R_POS**2)
            m, P = m + K * (z - m[0]), P - np.outer(K, P[0])
            est.append(m[0])
        out.append(est)
    return np.array(out).T


if __name__ == "__main__":
    truth, speed, rate, fixes = robot(0)
    est = np.array([m for m, _ in ekf(speed, rate, fixes)])
    dist = lambda p: np.linalg.norm(p - truth[:, :2], axis=1)  # noqa: E731
    print(f"position error (rms): fixes {rms(dist(fixes)):.3f} m, constant velocity "
          f"{rms(dist(cv_xy(fixes))):.3f} m, EKF {rms(dist(est[:, :2])):.3f} m")
    turning = np.abs(np.diff(np.r_[0.0, truth[:, 2]])) > 1e-9
    cv = dist(cv_xy(fixes))
    print(f"constant velocity: {rms(cv[~turning]):.3f} m going straight, "
          f"{rms(cv[turning]):.3f} m turning")
    print(f"EKF heading error (rms) {np.degrees(rms(est[:, 2] - truth[:, 2])):.2f} deg")
