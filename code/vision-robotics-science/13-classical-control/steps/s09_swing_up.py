"""Where the linear controller holds: LQR with the motor's 2 N m, from 20 and from 60 degrees.
Then a swing-up that pumps energy, u = 2 sign((E_top - E) w), with E = w^2 / 2 + 15 cos(angle)
a multiple of the rod's energy, handing over to LQR within 20 degrees of the top. 10 s."""
import numpy as np
from controlkit import dlqr, linearise
from lab.rl_control import PEND_DT, swing


def step(x, u):
    return swing(x, u[0])[0]


A, B = linearise(step, [0.0, 0.0], [0.0])
K = dlqr(A, B, np.diag([1.0, 0.1]), np.array([[0.001]]))[0]


def run(start, controller, seconds=10.0):
    """The time LQR took over, and the furthest angle from the top after that."""
    x, handed, worst = np.array([np.radians(start), 0.0]), None, 0.0
    for k in range(int(round(seconds / PEND_DT))):
        u, mode = controller(x)
        if mode == "lqr" and handed is None:
            handed = k * PEND_DT
        x = step(x, [u])
        if handed is not None:
            worst = max(worst, abs((x[0] + np.pi) % (2 * np.pi) - np.pi))
    return handed, np.degrees(worst)


def lqr(x):
    wrapped = (x[0] + np.pi) % (2 * np.pi) - np.pi
    return float((-K @ [wrapped, x[1]])[0]), "lqr"


def swing_up(x):
    wrapped = (x[0] + np.pi) % (2 * np.pi) - np.pi
    if abs(wrapped) < np.radians(20):
        return lqr(x)
    energy = 0.5 * x[1] ** 2 + 15 * np.cos(x[0])
    return 2.0 * np.sign((15.0 - energy) * x[1] + 1e-9), "pump"


for start in (20, 60):
    _, worst = run(start, lqr)
    print(f"LQR alone from {start} deg: furthest {worst:6.2f} deg from the top in 10 s")
handed, worst = run(180, swing_up)
print(f"swing-up from 180 deg: LQR takes over at {handed:.2f} s, "
      f"then furthest {worst:.2f} deg")
