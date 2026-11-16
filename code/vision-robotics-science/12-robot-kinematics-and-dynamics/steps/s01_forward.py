"""A new file: the two-link arm of lab/arm.py, its hand by forward kinematics at four
configurations, and the reachable set: an annulus between |l1 - l2| and l1 + l2."""
import numpy as np
from lab.arm import PlanarArm

arm = PlanarArm(lengths=(1.0, 0.8))
for q in ([0, 0], [np.pi / 2, 0], [np.pi / 2, -np.pi / 2], [0, np.pi]):
    x, y = arm.fk(q)
    q1, q2 = np.degrees(q)
    print(f"q = ({q1:5.0f}, {q2:5.0f}) deg: hand at ({x:5.2f}, {y:5.2f}) m")
rng = np.random.default_rng(0)
reach = np.linalg.norm([arm.fk(q) for q in rng.uniform(-np.pi, np.pi, (20000, 2))], axis=1)
print(f"20,000 random configurations: hand from {reach.min():.3f} to {reach.max():.3f} m "
      f"of the base")
print(f"annulus: {abs(arm.lengths[0] - arm.lengths[1]):.3f} to {arm.lengths.sum():.3f} m")
