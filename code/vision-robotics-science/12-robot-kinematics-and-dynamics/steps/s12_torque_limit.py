"""Motors have a torque limit. With 12 N m at each joint, the static torque g(q) decides
which configurations the arm can hold at all: the share of a grid of joint angles it can
hold, the stretched arm's lowest holdable angle, and what happens when the arm starts level
and each step asks for the torque that would hold it where it is."""
import numpy as np
from lab.arm import PlanarArm

arm = PlanarArm(lengths=(1.0, 0.8), masses=(1.0, 0.8), torque_limit=12.0, damping=0.5)
grid = np.radians(np.arange(-180, 180, 2.0))
need = np.array([[np.abs(arm.gravity_torque([a, b])).max() for b in grid] for a in grid])
print(f"holdable with 12 N m: {(need <= 12).mean():.1%} of joint configurations")
for a in (90, 60, 45, 40, 30, 0):
    tau = arm.gravity_torque([np.radians(a), 0.0])
    print(f"stretched at {a:2d} deg above level: shoulder needs {tau[0]:5.2f} N m: "
          f"{'holds' if abs(tau[0]) <= 12 else 'cannot hold'}")
level = arm.gravity_torque(np.zeros(2))[0]
lowest = np.degrees(np.arccos(12 / level))
print(f"lowest holdable when stretched: {lowest:.1f} deg above level")
q, qd = np.zeros(2), np.zeros(2)
for k in range(1, 6001):                 # each step asks for the torque that would hold q
    q, qd = arm.step(q, qd, arm.gravity_torque(q), 1e-3)
    if k in (100, 500, 2000, 6000):
        shoulder, elbow = np.degrees(q)
        print(f"holding where it is, {k / 1000:.1f} s: shoulder {shoulder:6.1f}, "
              f"elbow {elbow:5.1f} deg; fastest joint {np.abs(qd).max():.2f} rad/s")
