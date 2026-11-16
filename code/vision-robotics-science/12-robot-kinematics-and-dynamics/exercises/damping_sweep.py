"""Exercise 4: s07's line run on past the edge, for damping from 0.005 to 0.3. The fastest
joint, the largest lag while the line is 5 cm or more inside the reach, and the smallest
damping that keeps every joint under 180 deg/s."""
import numpy as np
from lab.arm import PlanarArm

arm = PlanarArm(lengths=(1.0, 0.8))
start, dt, gain = np.array([0.9, 0.9]), 1e-4, 10.0
direction = np.array([np.cos(0.35), np.sin(0.35)])
beyond = 2.0 * direction
length = np.linalg.norm(beyond - start)
v = 0.5 * (beyond - start) / length
q0 = np.array([0.3, 0.6])
for _ in range(8):
    q0 = q0 + np.linalg.solve(arm.jacobian(q0), start - arm.fk(q0))
chosen = None
for lam in (0.005, 0.01, 0.02, 0.03, 0.05, 0.1, 0.2, 0.3):
    q, fastest, lag = q0.copy(), 0.0, 0.0
    for k in range(int(length / 0.5 / dt)):
        want = start + k * dt * v
        if np.linalg.norm(want) < 1.75:
            lag = max(lag, np.linalg.norm(want - arm.fk(q)))
        J = arm.jacobian(q)
        qd = J.T @ np.linalg.solve(J @ J.T + lam**2 * np.eye(2), v + gain * (want - arm.fk(q)))
        fastest, q = max(fastest, np.degrees(np.abs(qd)).max()), q + dt * qd
    print(f"lambda {lam:5.3f}: fastest joint {fastest:6,.0f} deg/s, lag {lag * 1000:5.1f} mm")
    if chosen is None and fastest < 180:
        chosen = lam
print(f"smallest damping under 180 deg/s: {chosen}")
