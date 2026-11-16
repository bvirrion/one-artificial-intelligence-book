"""Weekend problem: a painting robot draws the line y = 0.4 m from x = 0.3 to x = 1.75 m at
0.5 m/s. The Jacobian at three poses; the joint speeds along the line (two links, elbow
up, closed form); where they pass a motor limit of 180 deg/s; the same line with three
links of the same total reach; and the singularity speed law near the end of the line."""
import numpy as np
from lab.arm import PlanarArm

arm = PlanarArm(lengths=(1.0, 0.8))
l1, l2 = arm.lengths
for q in ((0, 90), (30, 60), (0, 10)):
    print(f"J at q = {q} deg: {(arm.jacobian(np.radians(q)).round(4) + 0.0).tolist()}")


def elbow_up(x, y):
    q2 = -np.arccos((x * x + y * y - l1 * l1 - l2 * l2) / (2 * l1 * l2))
    return np.array([np.arctan2(y, x) - np.arctan2(l2 * np.sin(q2), l1 + l2 * np.cos(q2)), q2])


v, y, limit = np.array([0.5, 0.0]), 0.4, 180.0
edge = np.sqrt((l1 + l2) ** 2 - y * y)
xs = np.linspace(0.3, 1.75, 14501)
speeds = np.array([np.degrees(np.abs(np.linalg.solve(arm.jacobian(elbow_up(x, y)), v))).max()
                   for x in xs])
print(f"line ends {(edge - 1.75) * 100:.1f} cm from the edge of the workspace (x = {edge:.4f} m)")
for x in (0.3, 0.8, 1.3, 1.6, 1.7, 1.75):
    print(f"x = {x:.2f} m: fastest joint {speeds[np.argmin(np.abs(xs - x))]:6.1f} deg/s")
print(f"over {limit:.0f} deg/s from x = {xs[np.argmax(speeds > limit)]:.3f} m")

three = PlanarArm(lengths=(0.8, 0.6, 0.4), masses=(1.0, 1.0, 1.0))
q = np.array([0.0, -0.6, -0.6])
for _ in range(50):                               # Newton with the pseudo-inverse, to the start
    q = q + np.linalg.pinv(three.jacobian(q)) @ (np.array([0.3, y]) - three.fk(q))
dt, fastest = 1e-4, []
for k in range(int(1.45 / 0.5 / dt)):
    want = np.array([0.3 + 0.5 * k * dt, y])
    qd = np.linalg.pinv(three.jacobian(q)) @ (v + 10 * (want - three.fk(q)))
    fastest.append((want[0], np.degrees(np.abs(qd)).max()))
    q = q + dt * qd
fastest = np.array(fastest)
print(f"three links: fastest joint {fastest[:, 1].max():.1f} deg/s, at x = "
      f"{fastest[np.argmax(fastest[:, 1]), 0]:.3f} m; over {limit:.0f} deg/s from x = "
      f"{fastest[np.argmax(fastest[:, 1] > limit), 0]:.3f} m")

print("distance to the edge, smallest singular value, |v . u_min| / sigma_min, joint-speed norm:")
for d in (0.1, 0.03, 0.01, 0.003, 0.001):
    x = edge - d
    J = arm.jacobian(elbow_up(x, y))
    u, s, _ = np.linalg.svd(J)
    norm = np.degrees(np.linalg.norm(np.linalg.solve(J, v)))
    law = np.degrees(abs(v @ u[:, 1]) / s[1])
    print(f"  d = {d * 100:5.1f} cm: sigma_min {s[1]:.4f}, law {law:7.1f} deg/s, "
          f"norm {norm:7.1f} deg/s, norm x sqrt(d) {norm * np.sqrt(d):.2f}")
