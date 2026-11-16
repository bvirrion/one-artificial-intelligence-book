"""Figures of ch. 12: workspace.csv (hand positions over the reachable annulus, each with the
Jacobian's smallest singular value there), path.csv (the hand's path when the joints move at
constant speeds from A to B, with the straight line from A to B) and energy.csv (the gentle
swing's energy change against time, explicit and semi-implicit Euler at 1 ms and 10 ms)."""
from pathlib import Path

import numpy as np
from lab.arm import PlanarArm

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata/vision-robotics-science" / HERE.name


def elbow_up(arm, point):
    x, y = point
    l1, l2 = arm.lengths
    q2 = -np.arccos(np.clip((x * x + y * y - l1 * l1 - l2 * l2) / (2 * l1 * l2), -1, 1))
    return np.array([np.arctan2(y, x) - np.arctan2(l2 * np.sin(q2), l1 + l2 * np.cos(q2)), q2])


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    arm = PlanarArm(lengths=(1.0, 0.8))
    rows = ["x,y,smin"]
    for r in np.linspace(0.2, 1.8, 33):
        for a in np.linspace(0, 2 * np.pi, max(8, int(48 * r)), endpoint=False):
            q = np.array([0.0, np.arccos(np.clip((r * r - 1.64) / 1.6, -1, 1))])
            s = np.linalg.svd(arm.jacobian(q), compute_uv=False)[-1]
            rows.append(f"{r * np.cos(a):.4f},{r * np.sin(a):.4f},{s:.4f}")
    (OUT / "workspace.csv").write_text("\n".join(rows) + "\n", encoding="utf8")

    A, B = np.array([1.6, 0.2]), np.array([0.3, 0.9])
    qa, qb = elbow_up(arm, A), elbow_up(arm, B)
    rows = ["s,x,y,lx,ly"]
    for s in np.linspace(0, 1, 41):
        x, y = arm.fk(qa + s * (qb - qa))
        lx, ly = A + s * (B - A)
        rows.append(f"{s:.3f},{x:.4f},{y:.4f},{lx:.4f},{ly:.4f}")
    (OUT / "path.csv").write_text("\n".join(rows) + "\n", encoding="utf8")
    joints = ["k,x1,y1,x2,y2"]
    for k, q in enumerate((qa, qb)):
        p = arm.joints(q)
        joints.append(f"{k},{p[1, 0]:.4f},{p[1, 1]:.4f},{p[2, 0]:.4f},{p[2, 1]:.4f}")
    (OUT / "path_arms.csv").write_text("\n".join(joints) + "\n", encoding="utf8")

    rows = ["k,t,change"]                 # k: 0 explicit 1 ms, 1 semi 1 ms, 2 explicit 10 ms, 3 semi 10 ms
    for k, (integrator, dt) in enumerate((("explicit", 1e-3), ("semi-implicit", 1e-3),
                                          ("explicit", 1e-2), ("semi-implicit", 1e-2))):
        q, qd = np.array([-1.2, 0.2]), np.zeros(2)
        e0, every = arm.energy(q, qd), int(round(0.05 / dt))
        rows.append(f"{k},0.00,0.0000")
        for i in range(1, int(round(10 / dt)) + 1):
            q, qd = arm.step(q, qd, np.zeros(2), dt, integrator)
            if i % every == 0:
                rows.append(f"{k},{i * dt:.2f},{arm.energy(q, qd) - e0:.4f}")
    (OUT / "energy.csv").write_text("\n".join(rows) + "\n", encoding="utf8")
