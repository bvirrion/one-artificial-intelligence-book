"""Damped least squares: qd = J^T (J J^T + lambda^2 I)^-1 u, with u the line's velocity plus
a pull of 10 per second back to the point the hand should be at. The line now runs on 20 cm
past the edge of the workspace. For each damping: the fastest joint on the way, and how far
the hand ends from the nearest point it can reach; and the largest lag behind the line while
the line is still 5 cm or more inside the reach, the price of the damping."""
import numpy as np
from lab.arm import PlanarArm

arm = PlanarArm(lengths=(1.0, 0.8))


def damped(J, u, lam):
    return J.T @ np.linalg.solve(J @ J.T + lam**2 * np.eye(2), u)


start, dt, gain = np.array([0.9, 0.9]), 1e-4, 10.0
direction = np.array([np.cos(0.35), np.sin(0.35)])
beyond, nearest = 2.0 * direction, 1.8 * direction
length = np.linalg.norm(beyond - start)
v = 0.5 * (beyond - start) / length
q0 = np.array([0.3, 0.6])
for _ in range(8):                                   # Newton, as in s06: the hand at start
    q0 = q0 + np.linalg.solve(arm.jacobian(q0), start - arm.fk(q0))
for lam in (0.0, 0.01, 0.05, 0.2):
    q, fastest, lag = q0.copy(), 0.0, 0.0
    for k in range(int(length / 0.5 / dt)):
        want = start + k * dt * v
        if np.linalg.norm(want) < 1.75:
            lag = max(lag, np.linalg.norm(want - arm.fk(q)))
        qd = damped(arm.jacobian(q), v + gain * (want - arm.fk(q)), lam)
        fastest, q = max(fastest, np.degrees(np.abs(qd)).max()), q + dt * qd
    end = np.linalg.norm(nearest - arm.fk(q)) * 100
    print(f"lambda {lam:4.2f}: fastest joint {fastest:7,.0f} deg/s, "
          f"lag {lag * 1000:4.1f} mm, ends {end:.1f} cm from the edge")
