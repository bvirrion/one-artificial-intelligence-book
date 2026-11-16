"""The hook: to move the hand from A to B, move each joint at a constant speed from A's
configuration to B's. The hand's path is an arc, not the line from A to B."""
import numpy as np
from lab.arm import PlanarArm

arm = PlanarArm(lengths=(1.0, 0.8))


def elbow_up(point):
    """The configuration that puts the hand at point, elbow above the line (closed form)."""
    x, y = point
    l1, l2 = arm.lengths
    q2 = -np.arccos((x * x + y * y - l1 * l1 - l2 * l2) / (2 * l1 * l2))
    q1 = np.arctan2(y, x) - np.arctan2(l2 * np.sin(q2), l1 + l2 * np.cos(q2))
    return np.array([q1, q2])


A, B = np.array([1.6, 0.2]), np.array([0.3, 0.9])
qa, qb = elbow_up(A), elbow_up(B)
path = np.array([arm.fk(qa + s * (qb - qa)) for s in np.linspace(0, 1, 201)])
d, r = B - A, path - A
off = np.abs(d[0] * r[:, 1] - d[1] * r[:, 0]) / np.linalg.norm(d)
speed = np.linalg.norm(np.diff(path, axis=0), axis=1) * 200      # m per unit time, 1 s move
print(f"A = ({A[0]}, {A[1]}), B = ({B[0]}, {B[1]}): "
      f"a line {np.linalg.norm(B - A):.2f} m long")
print(f"joints move {np.degrees(qb - qa).round(1)} deg at constant speed")
print(f"hand leaves the line by up to {off.max():.2f} m, "
      f"at {np.argmax(off) / 2:.0f} % of the move")
print(f"path length {np.linalg.norm(np.diff(path, axis=0), axis=1).sum():.2f} m; "
      f"hand speed from {speed.min():.2f} to {speed.max():.2f} m/s")
