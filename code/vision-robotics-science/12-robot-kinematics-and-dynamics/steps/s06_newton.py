"""Inverse kinematics by the inverse Jacobian. First Newton's method on a target inside the
workspace; then the hand driven along a straight line at 0.5 m/s to a point on the edge
of the workspace, joint speeds from qd = J(q)^-1 v in steps of 0.1 ms; then the Jacobian
at full stretch."""
import numpy as np
from lab.arm import PlanarArm

arm = PlanarArm(lengths=(1.0, 0.8))
q, target = np.array([0.3, 0.6]), np.array([0.9, 0.9])
for k in range(6):
    error = target - arm.fk(q)
    print(f"Newton {k}: error {np.linalg.norm(error):.1e} m")
    q = q + np.linalg.solve(arm.jacobian(q), error)

edge = 1.8 * np.array([np.cos(0.35), np.sin(0.35)])
start, dt, speed = np.array([0.9, 0.9]), 1e-4, 0.5
v = speed * (edge - start) / np.linalg.norm(edge - start)
q, t = q.copy(), 0.0
for left in (0.5, 0.1, 0.01, 0.001):
    while np.linalg.norm(edge - arm.fk(q)) > left and t < 10:
        q, t = q + dt * np.linalg.solve(arm.jacobian(q), v), t + dt
    qd = np.linalg.solve(arm.jacobian(q), v)
    print(f"{left * 100:>6.2f} cm from the edge at t = {t:.3f} s: "
          f"elbow {np.degrees(q[1]):6.2f} deg, "
          f"joint speeds {np.degrees(np.abs(qd)).max():5,.0f} deg/s")
try:
    np.linalg.solve(arm.jacobian([0.35, 0.0]), v)
except np.linalg.LinAlgError as err:
    print(f"at full stretch: LinAlgError: {err}")
