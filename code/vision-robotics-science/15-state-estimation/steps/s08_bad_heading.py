"""The EKF told, confidently, that the robot faces the wrong way: the first heading is off
by 30, 90 or 150 degrees, with a standard deviation of 3 degrees. The worst position error,
what the filter claimed then, and when the heading comes back within 5 degrees for good."""
import numpy as np
from s07_ekf import ekf, robot

truth, speed, rate, fixes = robot(0)
for off in (30, 90, 150):
    out = ekf(speed, rate, fixes, m0=(0.0, 0.0, np.radians(off)), heading_sd=np.radians(3))
    m = np.array([o[0] for o in out])
    sd = np.sqrt([o[1][0, 0] + o[1][1, 1] for o in out])
    err = np.linalg.norm(m[:, :2] - truth[:, :2], axis=1)
    head = np.abs(np.degrees(np.angle(np.exp(1j * (m[:, 2] - truth[:, 2])))))
    k = int(err.argmax())
    back = np.flatnonzero(head >= 5)
    print(f"off {off:3d} deg: worst error {err[k]:5.2f} m at {(k + 1) * 0.1:4.1f} s, "
          f"the filter's sd then {sd[k]:.2f} m")
    print(f"             heading within 5 deg for good after "
          f"{(back[-1] + 2) * 0.1 if len(back) else 0.1:.1f} s")
