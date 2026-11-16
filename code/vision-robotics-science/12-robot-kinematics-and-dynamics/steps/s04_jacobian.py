"""The manipulator Jacobian of lab/arm.py: column j is the hand's offset from joint j turned
by 90 degrees. Checked row by row against central differences with lab.gradcheck, at three
configurations, and the hand velocity it predicts against a small step of the joints."""
import numpy as np
from lab.arm import PlanarArm
from lab.gradcheck import numeric_grad

arm = PlanarArm(lengths=(1.0, 0.8))
for q in ([0.3, 0.9], [1.2, -2.0], [0.0, 0.0]):
    J = arm.jacobian(q)
    rows = [numeric_grad(lambda x, k=k: arm.fk(x)[k], q) for k in range(2)]
    numeric = np.stack(rows)
    print(f"q = {np.round(q, 1)}: J = {(np.round(J, 3) + 0.0).tolist()}, "
          f"largest gap {np.abs(J - numeric).max():.1e}")
q, qd, dt = np.array([0.3, 0.9]), np.array([0.5, -1.0]), 1e-4
moved = (arm.fk(q + dt * qd) - arm.fk(q)) / dt
print(f"J qd = {np.round(arm.jacobian(q) @ qd, 4)}, "
      f"hand moved {np.round(moved, 4)} per second")
