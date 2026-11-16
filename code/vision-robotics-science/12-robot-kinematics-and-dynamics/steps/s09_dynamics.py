"""Dynamics: M(q) qdd + c(q, qd) + g(q) = tau, every term from lab/arm.py's recursive
Newton-Euler pass. The mass matrix as the elbow folds; the torque that holds the arm still;
and the torque the shoulder feels from the elbow's motion alone."""
import numpy as np
from lab.arm import PlanarArm

arm = PlanarArm(lengths=(1.0, 0.8), masses=(1.0, 0.8))
for q2 in (0, 90, 180):
    M = arm.mass_matrix([0.0, np.radians(q2)])
    print(f"elbow {q2:3d} deg: M = {M.round(3).tolist()} kg m^2, "
          f"eigenvalues {np.linalg.eigvalsh(M).round(3)}")
for q in ([0, 0], [45, 0], [90, 0], [0, 90]):
    tau = arm.gravity_torque(np.radians(q)).round(2) + 0.0
    print(f"holding q = ({q[0]:2d}, {q[1]:2d}) deg takes ({tau[0]:5.2f}, {tau[1]:4.2f}) N m")
q, qd = np.array([0.0, np.pi / 2]), np.array([0.0, 2.0])
coupling = arm.inverse_dynamics(q, qd, np.zeros(2), gravity=False).round(2) + 0.0
print(f"elbow swinging at 2 rad/s, shoulder still: velocity torques "
      f"({coupling[0]:.2f}, {coupling[1]:.2f}) N m")
