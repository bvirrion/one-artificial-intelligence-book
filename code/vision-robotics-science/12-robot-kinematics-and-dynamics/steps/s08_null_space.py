"""A third link: three joints for a two-dimensional hand, one direction of joint motion to
spare. The null-space projector N = I - J^+ J keeps the hand still while the joints climb the
gradient of the manipulability sqrt(det J J^T), out of a folded wrist. A small pull back to
the hand's point mops up the drift of the finite steps; the last line runs without it."""
import numpy as np
from lab.arm import PlanarArm

arm = PlanarArm(lengths=(0.7, 0.5, 0.3), masses=(1.0, 1.0, 1.0))
START = np.array([0.3, 0.05, 2.6])


def manipulability(q):
    J = arm.jacobian(q)
    return np.sqrt(max(np.linalg.det(J @ J.T), 0.0))


def gradient(f, q, h=1e-6):
    return np.array([(f(q + h * e) - f(q - h * e)) / (2 * h) for e in np.eye(len(q))])


def run(pull, report):
    q, dt = START.copy(), 1e-3
    hand = arm.fk(q)
    for k in range(3001):
        moved = np.linalg.norm(arm.fk(q) - hand) * 1000
        if report and k % 750 == 0:
            print(f"t = {k * dt:4.2f} s: joints {np.degrees(q).round(1)} deg, "
                  f"manipulability {manipulability(q):.3f}, hand moved {moved:.3f} mm")
        J = arm.jacobian(q)
        pinv = np.linalg.pinv(J)
        qd = (np.eye(3) - pinv @ J) @ (5.0 * gradient(manipulability, q))
        q = q + dt * (qd + pull * pinv @ (hand - arm.fk(q)))
    return moved


print(f"null space at the start: {np.linalg.svd(arm.jacobian(START))[2][-1].round(3)}")
run(pull=1000.0, report=True)
print(f"without the pull, after 3 s the hand has moved {run(pull=0.0, report=False):.1f} mm")
