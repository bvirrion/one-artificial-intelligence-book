"""A 3D Gaussian from a scale and a quaternion, projected with the Jacobian of the camera."""
import numpy as np
import splats
import torch
from lab.camera import Camera, intrinsics, look_at

cam = Camera(intrinsics(36.0, (32, 32)), *look_at((0, -4, 0), (0, 0, 0)), (32, 32))
half = np.radians(40) / 2                                 # 40 degrees about an axis
axis = np.array([0.3, 0.2, 1.0]) / np.linalg.norm([0.3, 0.2, 1.0])
q = torch.tensor([[np.cos(half), *(np.sin(half) * axis)]], dtype=torch.float32)
scale = torch.tensor([[0.3, 0.1, 0.05]])                  # metres along its own axes
mean = torch.tensor([[0.2, 0.0, 0.1]])

R = splats.quat_to_rot(q)[0]
cov = splats.covariance(scale, q)
print(f"R^T R = I: {torch.allclose(R.T @ R, torch.eye(3), atol=1e-6)}")
print(f"eigenvalues of Sigma {np.sqrt(torch.linalg.eigvalsh(cov[0]).numpy()).round(3)} "
      f"(square roots), scales {scale[0].numpy()}")

uv, cov2d, z = splats.project(mean, cov, cam)
lin = (cov2d[0] - 0.3 * torch.eye(2)).double().numpy()   # without the 0.3 px^2 blur
rng = np.random.default_rng(0)
pts = rng.multivariate_normal(mean[0].numpy(), cov[0].numpy(), 200_000)
mc = np.cov(cam.project(pts)[0].T)                        # the exact projection, sampled
print(f"centre {uv[0].numpy().round(2)}, depth {z.item():.2f} m")
print("Jacobian      ", lin.round(3).tolist())
print("Monte Carlo   ", mc.round(3).tolist())
print(f"relative error {np.linalg.norm(lin - mc) / np.linalg.norm(mc):.4f}")
