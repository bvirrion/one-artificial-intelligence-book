"""The odometry is lost: the filter must estimate the speed too. The state is (position,
speed), the model is constant velocity, and the speed's random wander becomes process noise
on the acceleration. Only the position readings come in."""
import numpy as np
from s01_sensors import DT, R_POS, drive, rms

F = np.array([[1.0, DT], [0.0, 1.0]])
H = np.array([[1.0, 0.0]])
G = np.array([[DT * DT / 2], [DT]])


def cv_filter(readings, accel_sd=0.5, r=R_POS**2):
    m, P, Q, out = np.array([0.0, 1.0]), np.diag([0.1**2, 0.5**2]), G @ G.T * accel_sd**2, []
    for z in readings:
        m, P = F @ m, F @ P @ F.T + Q                                    # predict
        S = H @ P @ H.T + r
        K = P @ H.T / S
        m, P = m + (K * (z - H @ m)).ravel(), (np.eye(2) - K @ H) @ P   # update
        out.append((m.copy(), P.copy()))
    return out


if __name__ == "__main__":
    x, _, readings = drive(0)
    speed = np.diff(np.r_[0.0, x]) / DT
    out = cv_filter(readings)
    m = np.array([o[0] for o in out])
    print(f"readings only: rms error {rms(m[:, 0] - x):.3f} m in position, "
          f"{rms(m[:, 1] - speed):.3f} m/s in speed")
    print(f"(the true speed runs from {speed.min():.2f} to {speed.max():.2f} m/s)")
