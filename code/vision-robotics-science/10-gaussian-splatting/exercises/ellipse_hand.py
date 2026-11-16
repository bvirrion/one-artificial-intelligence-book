"""Exercise 1: a Gaussian 4 m in front of a camera of focal length 36 px, scales 0.2 m
across and 0.05 m along the view, 0.1 m up: its image covariance by hand (J W Sigma W^T J^T
at the centre of the image), the footprint's half-axes at 3 sigma, and the code's answer."""
import _load  # noqa: F401
import numpy as np
import splats
import torch
from lab.camera import Camera, intrinsics, look_at

f, z = 36.0, 4.0
by_hand = np.diag([(f * 0.2 / z) ** 2, (f * 0.1 / z) ** 2])
print(f"by hand: Sigma' = diag({by_hand[0, 0]:.4f}, {by_hand[1, 1]:.4f}) px^2;"
      f" half-axes at 3 sigma {3 * f * 0.2 / z:.2f} and {3 * f * 0.1 / z:.2f} px")
cam = Camera(intrinsics(f, (32, 32)), *look_at((0, -z, 0), (0, 0, 0)), (32, 32))
cov = splats.covariance(torch.tensor([[0.2, 0.05, 0.1]]), torch.tensor([[1.0, 0, 0, 0]]))
_, cov2d, _ = splats.project(torch.zeros(1, 3), cov, cam)
print("code:", (cov2d[0] - 0.3 * torch.eye(2)).double().numpy().round(4).tolist())
