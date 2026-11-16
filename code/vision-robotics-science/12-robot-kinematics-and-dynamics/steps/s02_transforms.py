"""Forward kinematics as a chain of homogeneous transforms: each joint turns, each link
translates along its own x axis; the product's last column is the hand. Checked against
lab/arm.py at 1,000 random configurations, then a third link added by one entry."""
import numpy as np
from lab.arm import PlanarArm


def joint(theta, length):
    """Turn by theta about the joint, then move length along the new x axis (3 x 3)."""
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s, length * c], [s, c, length * s], [0.0, 0.0, 1.0]])


def chain(q, lengths):
    T = np.eye(3)
    for theta, length in zip(q, lengths, strict=True):
        T = T @ joint(theta, length)
    return T


rng = np.random.default_rng(1)
for lengths in ((1.0, 0.8), (1.0, 0.8, 0.5)):
    arm = PlanarArm(lengths, masses=[1.0] * len(lengths))
    qs = rng.uniform(-np.pi, np.pi, (1000, len(lengths)))
    gap = max(np.abs(chain(q, lengths)[:2, 2] - arm.fk(q)).max() for q in qs)
    T = chain(qs[0], lengths)
    print(f"{len(lengths)} links: largest difference from fk {gap:.1e} m; "
          f"hand frame turned {np.degrees(np.arctan2(T[1, 0], T[0, 0])):.1f} deg")
