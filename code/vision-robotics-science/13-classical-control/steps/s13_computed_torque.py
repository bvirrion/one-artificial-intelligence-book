"""Computed torque on the two-link arm of chapter 12: tau = M(q) (qdd_d + Kd e' + Kp e)
+ c(q, q') + g(q), from the arm's own model, so that the error obeys e'' + Kd e' + Kp e = 0.
The hand follows the straight line from A to B in 2 s; the same controller with a model
whose masses are 20 % too light, and plain PD with gravity compensation, for comparison."""
import numpy as np
from lab.arm import PlanarArm

TRUE = PlanarArm(lengths=(1.0, 0.8), masses=(1.0, 0.8))
LIGHT = PlanarArm(lengths=(1.0, 0.8), masses=(0.8, 0.64))
A, B = np.array([1.6, 0.2]), np.array([0.3, 0.9])
SECONDS, DT, KP, KD = 2.0, 1e-3, 100.0, 20.0


def elbow_up(point, l1=1.0, l2=0.8):
    x, y = point
    q2 = -np.arccos((x * x + y * y - l1 * l1 - l2 * l2) / (2 * l1 * l2))
    return np.array([np.arctan2(y, x) - np.arctan2(l2 * np.sin(q2), l1 + l2 * np.cos(q2)),
                     q2])


t = np.arange(0, SECONDS + DT / 2, DT)
s = 3 * (t / SECONDS) ** 2 - 2 * (t / SECONDS) ** 3      # a smooth start and stop
plan = np.array([elbow_up(A + si * (B - A)) for si in s])
plan_d = np.gradient(plan, DT, axis=0)
plan_dd = np.gradient(plan_d, DT, axis=0)


def track(model, full=True):
    q, qd, worst = plan[0].copy(), np.zeros(2), 0.0
    for k in range(len(t) - 1):
        e, ed = plan[k] - q, plan_d[k] - qd
        if full:
            tau = model.mass_matrix(q) @ (plan_dd[k] + KD * ed + KP * e) + model.bias(q, qd)
        else:
            tau = KP * e + KD * ed + model.gravity_torque(q)
        q, qd = TRUE.step(q, qd, tau, DT)
        hand = TRUE.fk(q)
        d, r = B - A, hand - A
        worst = max(worst, abs(d[0] * r[1] - d[1] * r[0]) / np.linalg.norm(d))
    return worst, np.linalg.norm(TRUE.fk(q) - B)


for name, model, full in (("computed torque, true model", TRUE, True),
                          ("computed torque, 20 % light", LIGHT, True),
                          ("PD plus gravity, true model", TRUE, False)):
    worst, end = track(model, full)
    print(f"{name}: off the line by up to {worst * 1000:4.1f} mm, "
          f"ends {end * 1000:4.1f} mm from B")
