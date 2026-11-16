"""A 1 kg cart on a rail, pushed by at most 2 N, controlled every 0.1 s; a wall at x = -1 m.
The cart starts at the centre moving towards the wall at 1.8 m/s, and LQR brings it back to
the centre, its force clipped to the motor's 2 N."""
import numpy as np
from scipy.linalg import solve_discrete_are

DT, U_MAX, WALL = 0.1, 2.0, -1.0
A = np.array([[1.0, DT], [0.0, 1.0]])       # exact for a force held constant over a step
B = np.array([[DT * DT / 2], [DT]])
Q, R = np.diag([1.0, 0.1]), np.array([[10.0]])
P = solve_discrete_are(A, B, Q, R)
K = np.linalg.solve(R + B.T @ P @ B, B.T @ P @ A)
print(f"LQR gain K = {K.round(3).ravel().tolist()}")
x, closest = np.array([0.0, -1.8]), 0.0
for k in range(1, 61):
    u = float(np.clip(-K @ x, -U_MAX, U_MAX)[0])
    x = A @ x + B[:, 0] * u
    closest = min(closest, x[0])
    if x[0] < WALL:
        print(f"step {k} ({k * DT:.1f} s): cart at {x[0]:.3f} m, speed {x[1]:.2f} m/s: "
              "into the wall")
        break
print(f"furthest left {closest:.3f} m")
