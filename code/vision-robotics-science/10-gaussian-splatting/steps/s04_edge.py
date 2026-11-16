"""Where the linearisation fails: large Gaussians, near the edge of a wide lens."""
import numpy as np
import splats
import torch
from lab.camera import Camera, intrinsics, look_at

R, t = look_at((0, -4, 0), (0, 0, 0))
rng = np.random.default_rng(0)
print("lens     where   scale (m)  error of the Jacobian  centre off by (px)")
for f in (36.0, 10.0):
    cam = Camera(intrinsics(f, (32, 32)), R, t, (32, 32))
    lens = f"{np.degrees(2 * np.arctan(16 / f)):.0f} deg"
    for where, u in (("centre", 16.0), ("edge", 3.0)):
        x = (u - 16) / f * 4.0                       # 4 m away, so it projects to column u
        for s in (0.1, 0.3, 0.6):
            cov = splats.covariance(torch.tensor([[s, s, s]]), torch.tensor([[1.0, 0, 0, 0]]))
            uv, cov2d, _ = splats.project(torch.tensor([[x, 0.0, 0.0]]), cov, cam)
            lin = (cov2d[0] - 0.3 * torch.eye(2)).double().numpy()
            pts = rng.multivariate_normal([x, 0, 0], cov[0].double().numpy(), 200_000)
            p = cam.project(pts)[0]                   # the exact projection, sampled
            err = np.linalg.norm(lin - np.cov(p.T)) / np.linalg.norm(np.cov(p.T))
            off = np.linalg.norm(p.mean(0) - uv[0].numpy())
            print(f"{lens:7s}  {where:6s}  {s:9.1f}  {err:21.3f}  {off:18.2f}")
