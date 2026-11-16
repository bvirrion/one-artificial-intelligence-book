"""Exercise 5: the three-link arm of s08 drives its hand 0.57 m along a straight line in
2 s, starting with joint 3 at 34 degrees; joint 3 must stay within 60 degrees of straight.
Minimum-norm joint speeds (the pseudo-inverse alone) against the same plus a null-space
term that pushes joint 3 back towards zero."""
import numpy as np
from lab.arm import PlanarArm

arm = PlanarArm(lengths=(0.7, 0.5, 0.3), masses=(1.0, 1.0, 1.0))
q0, dt = np.array([1.4, 0.9, 0.6]), 1e-3
a = arm.fk(q0)
v = np.array([0.2, -0.2])
for name, push in (("pseudo-inverse alone", 0.0), ("with the null-space push", 4.0)):
    q, worst, error = q0.copy(), 0.0, 0.0
    for k in range(2000):
        J = arm.jacobian(q)
        pinv = np.linalg.pinv(J)
        want = a + (k * dt) * v
        secondary = np.array([0.0, 0.0, -push * q[2]])
        qd = pinv @ (v + 10 * (want - arm.fk(q))) + (np.eye(3) - pinv @ J) @ secondary
        q = q + dt * qd
        worst = max(worst, abs(np.degrees(q[2])))
        error = max(error, np.linalg.norm(want + dt * v - arm.fk(q)))
    print(f"{name}: joint 3 reaches {worst:.1f} deg; hand off the line by at most "
          f"{error * 1000:.2f} mm")
