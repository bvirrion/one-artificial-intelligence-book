"""LQR for the pendulum: minimise the sum of x'Qx + u'Ru over every future step, with
Q = diag(1, 0.1) and R = 0.001, the weights of Book 4's pendulum reward. The Riccati
iteration, the gain K of u = -K x, the closed loop's eigenvalues, and a start 10 deg off."""
import numpy as np
from controlkit import dlqr, linearise
from lab.rl_control import PEND_DT, swing


def step(x, u):
    return swing(x, u[0])[0]


A, B = linearise(step, [0.0, 0.0], [0.0])
Q, R = np.diag([1.0, 0.1]), np.array([[0.001]])
K, P, iterations = dlqr(A, B, Q, R)
print(f"Riccati iteration converged in {iterations} steps; K = {K.round(3).ravel().tolist()}")
print(f"closed-loop eigenvalues {np.linalg.eigvals(A - B @ K).round(4)}, "
      f"largest modulus {np.abs(np.linalg.eigvals(A - B @ K)).max():.4f}")
x, peak = np.array([np.radians(10.0), 0.0]), 0.0
for k in range(1, 41):
    u = -K @ x
    peak = max(peak, abs(u[0]))
    x = step(x, u)
    if k in (5, 10, 20, 40):
        print(f"from 10 deg, {k * PEND_DT:.2f} s: angle {np.degrees(x[0]):7.3f} deg")
print(f"largest torque asked {peak:.2f} N m (the motor gives 2)")
