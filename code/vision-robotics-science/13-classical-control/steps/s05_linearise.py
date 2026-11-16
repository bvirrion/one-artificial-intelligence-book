"""A new file: the pendulum of lab/rl_control.py (a 1 kg, 1 m rod, angle 0 upright, steps of
50 ms, torque at most 2 N m) linearised about the top by central differences of its step;
the eigenvalues of A, and how fast a tilt of one degree grows with no torque."""
import numpy as np
from controlkit import linearise
from lab.rl_control import PEND_DT, swing


def step(x, u):
    return swing(x, u[0])[0]


A, B = linearise(step, [0.0, 0.0], [0.0])
print(f"A = {A.round(4).tolist()}, B = {B.round(4).ravel().tolist()}")
lam = np.sort(np.linalg.eigvals(A))
rates = np.log(lam) / PEND_DT
print(f"eigenvalues of A: {lam.round(4)}, rates {rates.round(3)} per second")
x, x_lin = np.array([np.radians(1.0), 0.0]), np.array([np.radians(1.0), 0.0])
for k in range(1, 21):
    x, x_lin = step(x, [0.0]), A @ x_lin
    if k % 5 == 0:
        print(f"no torque, {k * PEND_DT:.2f} s: angle {np.degrees(x[0]):5.2f} deg, "
              f"linear model {np.degrees(x_lin[0]):5.2f} deg")
