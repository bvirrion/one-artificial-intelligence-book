"""Exercise 8: a spatial arm of three revolute joints, a base that turns about the vertical
z axis and two pitch joints (links of 1.0 and 0.8 m), by 4 x 4 homogeneous transforms. Its
Jacobian by the column rule, axis x (hand - joint), against central differences; and its
singular values at an ordinary configuration, stretched out, and with the hand on the
vertical axis above the base."""
import numpy as np


def turn(axis, angle):
    x, y, z = axis
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    T = np.eye(4)
    T[:3, :3] = np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * k @ k
    return T


def move(length):
    T = np.eye(4)
    T[0, 3] = length
    return T


AXES = [(0, 0, 1), (0, -1, 0), (0, -1, 0)]      # pitch about -y lifts the link from x to z
LENGTHS = [0.0, 1.0, 0.8]


def frames(q):
    T, out = np.eye(4), []
    for axis, angle, length in zip(AXES, q, LENGTHS, strict=True):
        T = T @ turn(axis, angle)
        out.append((T[:3, :3] @ np.array(axis, float), T[:3, 3].copy()))
        T = T @ move(length)
    return out, T[:3, 3]


def jacobian(q):
    joints, hand = frames(q)
    return np.stack([np.cross(w, hand - p) for w, p in joints], 1)


q, h = np.radians([30, 40, -70]), 1e-6
numeric = np.stack([(frames(q + h * e)[1] - frames(q - h * e)[1]) / (2 * h) for e in np.eye(3)], 1)
print(f"hand at q = (30, 40, -70) deg: {frames(q)[1].round(4)} m")
print(f"column rule against central differences: largest gap {np.abs(jacobian(q) - numeric).max():.1e}")
for name, deg in (("ordinary", (30, 40, -70)), ("stretched out", (30, 20, 0)),
                  ("hand above the base", (30, 60, np.degrees(np.arccos(-0.5 / 0.8)) - 60))):
    q = np.radians(deg)
    s = np.linalg.svd(jacobian(q), compute_uv=False)
    x, y, z = frames(q)[1]
    print(f"{name}: hand ({x:.3f}, {y:.3f}, {z:.3f}), singular values {s.round(4)}")
