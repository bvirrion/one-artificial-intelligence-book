"""The Jacobian's singular values as the elbow opens: the smallest one falls to zero at full
stretch (q2 = 0) and folded back (q2 = 180 deg), where the hand cannot move along the arm;
and its determinant, l1 l2 sin(q2), for a two-link arm."""
import numpy as np
from lab.arm import PlanarArm

arm = PlanarArm(lengths=(1.0, 0.8))
heads = (("q2 deg", 7), ("reach m", 9), ("sigma max", 11), ("sigma min", 11),
         ("condition", 11), ("det", 9))
print("".join(f"{h:>{w}}" for h, w in heads))
for q2 in (90, 45, 20, 10, 5, 1, 0, 179):
    q = np.array([0.4, np.radians(q2)])
    s = np.linalg.svd(arm.jacobian(q), compute_uv=False)
    cond = s[0] / s[1] if s[1] > 1e-12 else np.inf
    print(f"{q2:>7}{np.linalg.norm(arm.fk(q)):>9.3f}{s[0]:>11.3f}{s[1]:>11.4f}{cond:>11.1f}"
          f"{np.linalg.det(arm.jacobian(q)):>9.4f}")
q = np.array([0.4, 0.0])
u, s, vt = np.linalg.svd(arm.jacobian(q))
print(f"at full stretch the lost direction is {np.round(u[:, 1], 3)}, along the arm "
      f"{np.round(arm.fk(q) / np.linalg.norm(arm.fk(q)), 3)}")
