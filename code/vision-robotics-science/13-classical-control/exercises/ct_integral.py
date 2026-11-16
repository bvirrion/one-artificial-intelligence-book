"""Exercise 7: computed torque from the 20 %-light model of s13, with an integral of the
joint error added to the outer loop, tau = M (qdd_d + Kd e' + Kp e + Ki int e) + c + g;
the largest distance from the line and the end error for four gains Ki."""
import numpy as np
from lab.arm import PlanarArm

TRUE = PlanarArm(lengths=(1.0, 0.8), masses=(1.0, 0.8))
LIGHT = PlanarArm(lengths=(1.0, 0.8), masses=(0.8, 0.64))
A, B = np.array([1.6, 0.2]), np.array([0.3, 0.9])
SECONDS, DT, KP, KD = 2.0, 1e-3, 100.0, 20.0


def elbow_up(point, l1=1.0, l2=0.8):
    x, y = point
    q2 = -np.arccos((x * x + y * y - l1 * l1 - l2 * l2) / (2 * l1 * l2))
    return np.array([np.arctan2(y, x) - np.arctan2(l2 * np.sin(q2), l1 + l2 * np.cos(q2)), q2])


t = np.arange(0, SECONDS + DT / 2, DT)
s = 3 * (t / SECONDS) ** 2 - 2 * (t / SECONDS) ** 3
plan = np.array([elbow_up(A + si * (B - A)) for si in s])
plan_d = np.gradient(plan, DT, axis=0)
plan_dd = np.gradient(plan_d, DT, axis=0)


def track(ki):
    q, qd, integral, worst = plan[0].copy(), np.zeros(2), np.zeros(2), 0.0
    for k in range(len(t) - 1):
        e, ed = plan[k] - q, plan_d[k] - qd
        integral += DT * e
        tau = LIGHT.mass_matrix(q) @ (plan_dd[k] + KD * ed + KP * e + ki * integral) + LIGHT.bias(q, qd)
        q, qd = TRUE.step(q, qd, tau, DT)
        d, r = B - A, TRUE.fk(q) - A
        worst = max(worst, abs(d[0] * r[1] - d[1] * r[0]) / np.linalg.norm(d))
    return worst, np.linalg.norm(TRUE.fk(q) - B)


for ki in (0.0, 100.0, 300.0, 1000.0):
    worst, end = track(ki)
    print(f"Ki {ki:6.1f}: off the line by up to {worst * 1000:5.1f} mm, ends {end * 1000:5.1f} mm from B")
